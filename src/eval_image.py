"""
Image-Based Evaluation for PDF Obfuscation - Educational/Research Use Only

ETHICAL DISCLAIMER: This code is intended for educational, research, and legitimate 
document protection purposes only. Do not use for illegal activities.

This module provides comprehensive evaluation methods for PDFs containing images,
including visual similarity analysis, OCR degradation measurement, and structural
layout comparison.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import numpy as np

from .utils import Config, is_available

logger = logging.getLogger(__name__)

def extract_images_from_pdf(pdf_path: str) -> List[Dict]:
    """Extract all images from PDF pages as numpy arrays with metadata."""
    try:
        import fitz  # PyMuPDF
        from PIL import Image
        import io
        
        doc = fitz.open(pdf_path)
        all_images = []
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            
            # Method 1: Extract individual embedded images with better detection
            image_list = page.get_images(full=True)
            logger.info(f"Page {page_num + 1}: Found {len(image_list)} potential images")
            for img_index, img in enumerate(image_list):
                try:
                    xref = img[0]
                    pix = fitz.Pixmap(doc, xref)
                    logger.info(f"  Image {img_index + 1}: colorspace={pix.n-pix.alpha}, width={pix.width}, height={pix.height}")
                    
                    # Handle different color spaces including CMYK
                    if pix.n - pix.alpha <= 4:  # GRAY, RGB, or CMYK
                        # Convert CMYK to RGB if needed
                        if pix.n - pix.alpha == 4:  # CMYK
                            pix = fitz.Pixmap(fitz.csRGB, pix)
                        
                        img_data = pix.pil_tobytes(format="PNG")
                        pil_img = Image.open(io.BytesIO(img_data))
                        img_array = np.array(pil_img)
                        
                        # Filter out very small images (likely icons or decorative elements) 
                        # Lowered threshold to capture more images
                        if img_array.shape[0] > 30 and img_array.shape[1] > 30:
                            all_images.append({
                                'image': img_array,
                                'page': page_num + 1,
                                'index': img_index + 1,
                                'type': 'embedded',
                                'size': img_array.shape[:2] if len(img_array.shape) >= 2 else (0, 0),
                                'xref': xref
                            })
                            logger.info(f"  ✓ Added embedded image {img_index + 1}: {img_array.shape}")
                        else:
                            logger.info(f"  ✗ Skipped small image {img_index + 1}: {img_array.shape}")
                    else:
                        logger.info(f"  ✗ Unsupported colorspace for image {img_index + 1}")
                    pix = None
                except Exception as e:
                    logger.warning(f"Failed to extract embedded image {img_index} from page {page_num + 1}: {e}")
            
            # Method 2: Also get full page render as fallback
            pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
            pil_img = Image.open(io.BytesIO(pix.pil_tobytes(format="PNG")))
            page_array = np.array(pil_img)
            
            all_images.append({
                'image': page_array,
                'page': page_num + 1,
                'index': 0,
                'type': 'full_page',
                'size': page_array.shape[:2]
            })
            
        doc.close()
        
        # Sort embedded images by size (larger first) for more consistent matching
        embedded_images = [img for img in all_images if img['type'] == 'embedded']
        embedded_images.sort(key=lambda x: x['size'][0] * x['size'][1], reverse=True)
        
        full_page_images = [img for img in all_images if img['type'] == 'full_page']
        
        # Reconstruct the list with sorted embedded images first
        all_images = embedded_images + full_page_images
        
        return all_images
    except Exception as e:
        logger.error(f"Failed to extract images from {pdf_path}: {e}")
        return []


def visual_similarity_metrics(img1: np.ndarray, img2: np.ndarray) -> Dict[str, float]:
    """Calculate multiple visual similarity metrics between two images."""
    try:
        # Ensure images are same size
        if img1.shape != img2.shape:
            from PIL import Image
            pil1 = Image.fromarray(img1)
            pil2 = Image.fromarray(img2)
            
            # Resize to smaller dimensions
            target_size = (min(img1.shape[1], img2.shape[1]), 
                          min(img1.shape[0], img2.shape[0]))
            pil1 = pil1.resize(target_size)
            pil2 = pil2.resize(target_size)
            
            img1 = np.array(pil1)
            img2 = np.array(pil2)
        
        metrics = {}
        
        # 1. Mean Squared Error (MSE)
        mse = np.mean((img1.astype(float) - img2.astype(float)) ** 2)
        metrics['mse'] = float(mse)
        
        # 2. Peak Signal-to-Noise Ratio (PSNR)
        if mse > 0:
            psnr = 20 * np.log10(255.0 / np.sqrt(mse))
            metrics['psnr'] = float(psnr)
        else:
            metrics['psnr'] = float('inf')
        
        # 3. Structural Similarity Index (SSIM) - simplified version
        if is_available("skimage"):
            try:
                from skimage.metrics import structural_similarity as ssim
                
                # Convert to grayscale if needed
                if len(img1.shape) == 3:
                    img1_gray = np.mean(img1, axis=2)
                    img2_gray = np.mean(img2, axis=2)
                else:
                    img1_gray = img1
                    img2_gray = img2
                
                ssim_score = ssim(img1_gray, img2_gray, data_range=255)
                metrics['ssim'] = float(ssim_score)
            except Exception as e:
                logger.warning(f"SSIM calculation failed: {e}")
                metrics['ssim'] = 0.0
        else:
            # Simple correlation-based similarity
            img1_flat = img1.flatten().astype(float)
            img2_flat = img2.flatten().astype(float)
            correlation = np.corrcoef(img1_flat, img2_flat)[0, 1]
            metrics['ssim'] = float(correlation) if not np.isnan(correlation) else 0.0
        
        # 4. Histogram similarity
        hist1 = np.histogram(img1, bins=256, range=(0, 256))[0]
        hist2 = np.histogram(img2, bins=256, range=(0, 256))[0]
        
        # Chi-square distance
        chi_square = np.sum((hist1 - hist2) ** 2 / (hist1 + hist2 + 1e-10))
        metrics['histogram_similarity'] = float(1.0 / (1.0 + chi_square))
        
        return metrics
        
    except Exception as e:
        logger.error(f"Visual similarity calculation failed: {e}")
        return {'mse': 0.0, 'psnr': 0.0, 'ssim': 0.0, 'histogram_similarity': 0.0}


def ai_image_description_analysis(before_img: np.ndarray, after_img: np.ndarray) -> Dict[str, Any]:
    """Analyze AI-based image description capability degradation with enhanced sensitivity."""
    results = {}
    
    try:
        # Try to use different AI models for image description
        description_before = ""
        description_after = ""
        
        # Method 1: Try BLIP (Bootstrapping Language-Image Pre-training)
        if is_available("transformers"):
            try:
                from transformers import BlipProcessor, BlipForConditionalGeneration
                from PIL import Image
                import torch
                
                processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
                model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
                
                # Convert numpy arrays to PIL Images
                pil_before = Image.fromarray(before_img)
                pil_after = Image.fromarray(after_img)
                
                # Generate multiple descriptions with different parameters for better sensitivity
                descriptions_before = []
                descriptions_after = []
                
                # Standard description
                inputs_before = processor(pil_before, return_tensors="pt")
                inputs_after = processor(pil_after, return_tensors="pt")
                
                with torch.no_grad():
                    # Generate with different temperatures for diversity
                    for temp in [0.7, 1.0]:
                        out_before = model.generate(**inputs_before, max_length=80, temperature=temp, do_sample=True, num_return_sequences=1)
                        out_after = model.generate(**inputs_after, max_length=80, temperature=temp, do_sample=True, num_return_sequences=1)
                        
                        desc_before = processor.decode(out_before[0], skip_special_tokens=True)
                        desc_after = processor.decode(out_after[0], skip_special_tokens=True)
                        
                        descriptions_before.append(desc_before)
                        descriptions_after.append(desc_after)
                
                # Use the most detailed description
                description_before = max(descriptions_before, key=len)
                description_after = max(descriptions_after, key=len)
                
                logger.info(f"BLIP description before: {description_before}")
                logger.info(f"BLIP description after: {description_after}")
                
                results['method'] = 'BLIP'
                results['all_descriptions_before'] = descriptions_before
                results['all_descriptions_after'] = descriptions_after
                
            except Exception as e:
                logger.warning(f"BLIP image captioning failed: {e}")
                
        # Method 2: Fallback to simple visual feature analysis
        if not description_before or not description_after:
            description_before = _generate_simple_description(before_img)
            description_after = _generate_simple_description(after_img)
            results['method'] = 'Simple Visual Analysis'
        
        # Enhanced comparison with multiple similarity metrics
        if description_before and description_after:
            # Multiple text similarity measures for better sensitivity
            similarities = []
            
            if is_available("rapidfuzz"):
                import rapidfuzz
                # Different similarity algorithms
                ratio_sim = rapidfuzz.fuzz.ratio(description_before, description_after) / 100.0
                partial_sim = rapidfuzz.fuzz.partial_ratio(description_before, description_after) / 100.0
                token_sim = rapidfuzz.fuzz.token_sort_ratio(description_before, description_after) / 100.0
                
                similarities = [ratio_sim, partial_sim, token_sim]
                desc_similarity = np.mean(similarities)
                
                results['similarity_details'] = {
                    'ratio': ratio_sim,
                    'partial': partial_sim, 
                    'token_sort': token_sim,
                    'mean': desc_similarity
                }
            else:
                # Simple character-based similarity
                common_chars = sum(1 for a, b in zip(description_before, description_after) if a == b)
                max_len = max(len(description_before), len(description_after))
                desc_similarity = common_chars / max_len if max_len > 0 else 1.0
            
            # Semantic keyword analysis for additional sensitivity
            before_keywords = set(description_before.lower().split())
            after_keywords = set(description_after.lower().split()) 
            
            keyword_overlap = len(before_keywords & after_keywords)
            keyword_total = len(before_keywords | after_keywords)
            keyword_similarity = keyword_overlap / keyword_total if keyword_total > 0 else 1.0
            
            # Combined similarity (weighted average)
            combined_similarity = (desc_similarity * 0.7 + keyword_similarity * 0.3)
            
            results.update({
                'description_before': description_before,
                'description_after': description_after,
                'description_similarity': combined_similarity,
                'description_degradation': 1.0 - combined_similarity,
                'keyword_similarity': keyword_similarity,
                'text_similarity': desc_similarity,
                'before_length': len(description_before),
                'after_length': len(description_after),
                'before_keywords': list(before_keywords),
                'after_keywords': list(after_keywords)
            })
        else:
            results.update({
                'description_similarity': 0.0,
                'description_degradation': 0.0,
                'error': 'Failed to generate descriptions'
            })
            
    except Exception as e:
        logger.error(f"AI description analysis failed: {e}")
        results = {
            'description_similarity': 0.0, 
            'description_degradation': 0.0,
            'error': str(e)
        }
    
    return results


def comprehensive_ai_description_analysis(before_images: List[Dict], after_images: List[Dict]) -> Dict[str, Any]:
    """Comprehensive AI description analysis for all images."""
    results = {
        'method': 'Unknown',
        'total_images': 0,
        'analyzed_images': 0,
        'individual_results': [],
        'overall_degradation': 0.0,
        'overall_similarity': 0.0
    }
    
    try:
        # Filter to compare similar image types
        before_embedded = [img for img in before_images if img['type'] == 'embedded']
        after_embedded = [img for img in after_images if img['type'] == 'embedded']
        
        logger.info(f"Found {len(before_embedded)} before embedded images and {len(after_embedded)} after embedded images")
        
        # Strategy: Analyze all available images, prioritizing embedded images
        # If we have mismatched counts, analyze what we can
        before_to_analyze = before_embedded.copy()
        after_to_analyze = after_embedded.copy()
        
        # If there's a mismatch, supplement with full page images if needed
        if len(before_embedded) != len(after_embedded):
            logger.info(f"Embedded image count mismatch: {len(before_embedded)} vs {len(after_embedded)}")
            
            # Add full page images to fill gaps, but prioritize the one with more embedded images
            before_full = [img for img in before_images if img['type'] == 'full_page']
            after_full = [img for img in after_images if img['type'] == 'full_page']
            
            # Strategy: Try to match as many images as possible
            max_to_analyze = max(len(before_embedded), len(after_embedded))
            
            # Extend the shorter list with full page images
            while len(before_to_analyze) < max_to_analyze and before_full:
                before_to_analyze.append(before_full.pop(0))
            while len(after_to_analyze) < max_to_analyze and after_full:
                after_to_analyze.append(after_full.pop(0))
        
        # If still no embedded images, use full page images
        if not before_to_analyze or not after_to_analyze:
            before_to_analyze = [img for img in before_images if img['type'] == 'full_page']
            after_to_analyze = [img for img in after_images if img['type'] == 'full_page']
            logger.info(f"Using full page images for analysis: {len(before_to_analyze)} vs {len(after_to_analyze)}")
        else:
            logger.info(f"Using mixed image types for analysis: {len(before_to_analyze)} vs {len(after_to_analyze)}")
        
        # Debug: print image details
        for i, img in enumerate(before_to_analyze):
            logger.info(f"Before image {i+1}: type={img['type']}, page={img['page']}, size={img['size']}")
        for i, img in enumerate(after_to_analyze):
            logger.info(f"After image {i+1}: type={img['type']}, page={img['page']}, size={img['size']}")
        
        min_images = min(len(before_to_analyze), len(after_to_analyze))
        total_images_to_analyze = max(len(before_to_analyze), len(after_to_analyze))
        results['total_images'] = total_images_to_analyze
        
        if total_images_to_analyze == 0:
            return results
        
        total_degradation = 0.0
        total_similarity = 0.0
        analyzed_count = 0
        
        # Analyze all images up to the maximum available
        for i in range(total_images_to_analyze):
            # Handle cases where one list is shorter
            if i < len(before_to_analyze) and i < len(after_to_analyze):
                # Normal paired analysis
                before_img = before_to_analyze[i]['image']
                after_img = after_to_analyze[i]['image']
                
                # Analyze individual image
                individual_result = ai_image_description_analysis(before_img, after_img)
                
                # Add metadata
                individual_result.update({
                    'image_index': i + 1,
                    'before_info': {
                        'page': before_to_analyze[i]['page'],
                        'type': before_to_analyze[i]['type'],
                        'size': before_to_analyze[i]['size']
                    },
                    'after_info': {
                        'page': after_to_analyze[i]['page'], 
                        'type': after_to_analyze[i]['type'],
                        'size': after_to_analyze[i]['size']
                    }
                })
                
                results['individual_results'].append(individual_result)
                
                if 'description_degradation' in individual_result:
                    total_degradation += individual_result['description_degradation']
                    total_similarity += individual_result.get('description_similarity', 0.0)
                    analyzed_count += 1
                
                if 'method' in individual_result:
                    results['method'] = individual_result['method']
            
            elif i < len(before_to_analyze):
                # Before image exists but no corresponding after image
                # Compare against full page if available
                before_img = before_to_analyze[i]['image']
                
                # Use the best available after image (prefer full page)
                if after_to_analyze:
                    after_img = after_to_analyze[-1]['image']  # Use last available after image
                    
                    individual_result = ai_image_description_analysis(before_img, after_img)
                    individual_result.update({
                        'image_index': i + 1,
                        'note': 'Unmatched before image compared to full page',
                        'before_info': {
                            'page': before_to_analyze[i]['page'],
                            'type': before_to_analyze[i]['type'],
                            'size': before_to_analyze[i]['size']
                        },
                        'after_info': {
                            'page': after_to_analyze[-1]['page'], 
                            'type': after_to_analyze[-1]['type'],
                            'size': after_to_analyze[-1]['size']
                        }
                    })
                    
                    results['individual_results'].append(individual_result)
                    
                    if 'description_degradation' in individual_result:
                        total_degradation += individual_result['description_degradation']
                        total_similarity += individual_result.get('description_similarity', 0.0)
                        analyzed_count += 1
        
        # Calculate overall metrics
        if analyzed_count > 0:
            results['overall_degradation'] = total_degradation / analyzed_count
            results['overall_similarity'] = total_similarity / analyzed_count
            results['analyzed_images'] = analyzed_count
        
        return results
        
    except Exception as e:
        logger.error(f"Comprehensive AI description analysis failed: {e}")
        results['error'] = str(e)
        return results
    """Analyze AI-based image description capability degradation."""
    results = {}
    
    try:
        # Try to use different AI models for image description
        description_before = ""
        description_after = ""
        
        # Method 1: Try BLIP (Bootstrapping Language-Image Pre-training)
        if is_available("transformers"):
            try:
                from transformers import BlipProcessor, BlipForConditionalGeneration
                from PIL import Image
                import torch
                
                processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
                model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
                
                # Convert numpy arrays to PIL Images
                pil_before = Image.fromarray(before_img)
                pil_after = Image.fromarray(after_img)
                
                # Generate descriptions
                inputs_before = processor(pil_before, return_tensors="pt")
                inputs_after = processor(pil_after, return_tensors="pt")
                
                with torch.no_grad():
                    out_before = model.generate(**inputs_before, max_length=50)
                    out_after = model.generate(**inputs_after, max_length=50)
                
                description_before = processor.decode(out_before[0], skip_special_tokens=True)
                description_after = processor.decode(out_after[0], skip_special_tokens=True)
                
                logger.info(f"BLIP description before: {description_before}")
                logger.info(f"BLIP description after: {description_after}")
                
                results['method'] = 'BLIP'
                
            except Exception as e:
                logger.warning(f"BLIP image captioning failed: {e}")
                
        # Method 2: Fallback to simple visual feature analysis
        if not description_before or not description_after:
            description_before = _generate_simple_description(before_img)
            description_after = _generate_simple_description(after_img)
            results['method'] = 'Simple Visual Analysis'
        
        # Compare descriptions
        if description_before and description_after:
            # Text similarity between descriptions
            if is_available("rapidfuzz"):
                import rapidfuzz
                desc_similarity = rapidfuzz.fuzz.ratio(description_before, description_after) / 100.0
            else:
                # Simple character-based similarity
                common_chars = sum(1 for a, b in zip(description_before, description_after) if a == b)
                max_len = max(len(description_before), len(description_after))
                desc_similarity = common_chars / max_len if max_len > 0 else 1.0
            
            results.update({
                'description_before': description_before,
                'description_after': description_after,
                'description_similarity': desc_similarity,
                'description_degradation': 1.0 - desc_similarity,
                'before_length': len(description_before),
                'after_length': len(description_after)
            })
        else:
            results.update({
                'description_similarity': 0.0,
                'description_degradation': 0.0,
                'error': 'Failed to generate descriptions'
            })
            
    except Exception as e:
        logger.error(f"AI description analysis failed: {e}")
        results = {
            'description_similarity': 0.0, 
            'description_degradation': 0.0,
            'error': str(e)
        }
    
    return results


def _generate_simple_description(img: np.ndarray) -> str:
    """Generate simple description based on visual features."""
    try:
        # Basic visual feature analysis
        height, width = img.shape[:2]
        
        # Color analysis
        if len(img.shape) == 3:
            mean_color = np.mean(img, axis=(0, 1))
            dominant_channel = ['red', 'green', 'blue'][np.argmax(mean_color)]
            brightness = np.mean(img)
        else:
            brightness = np.mean(img)
            dominant_channel = 'grayscale'
        
        # Edge/complexity analysis
        if len(img.shape) == 3:
            gray = np.mean(img, axis=2)
        else:
            gray = img
        
        # Simple edge detection
        gx = np.gradient(gray, axis=1)
        gy = np.gradient(gray, axis=0)
        edges = np.sqrt(gx**2 + gy**2)
        edge_density = np.mean(edges > np.percentile(edges, 85))
        
        # Generate description
        size_desc = "large" if width * height > 500000 else "medium" if width * height > 100000 else "small"
        brightness_desc = "bright" if brightness > 180 else "dark" if brightness < 80 else "normal brightness"
        complexity_desc = "detailed" if edge_density > 0.15 else "simple"
        
        description = f"A {size_desc} {complexity_desc} image with {brightness_desc} and {dominant_channel} tones"
        
        return description
        
    except Exception as e:
        logger.error(f"Simple description generation failed: {e}")
        return "Image analysis failed"


def ocr_degradation_analysis(before_img: np.ndarray, after_img: np.ndarray) -> Dict[str, float]:
    """Analyze OCR performance degradation between before/after images."""
    results = {}
    
    try:
        if is_available("easyocr"):
            import easyocr
            reader = easyocr.Reader(['en'])
            
            # OCR on original image
            before_text = reader.readtext(before_img, detail=0)
            before_text_str = ' '.join(before_text) if before_text else ""
            
            # OCR on obfuscated image  
            after_text = reader.readtext(after_img, detail=0)
            after_text_str = ' '.join(after_text) if after_text else ""
            
            # Calculate text similarity
            if is_available("rapidfuzz"):
                import rapidfuzz
                similarity = rapidfuzz.fuzz.ratio(before_text_str, after_text_str) / 100.0
            else:
                # Simple character-based similarity
                common_chars = sum(1 for a, b in zip(before_text_str, after_text_str) if a == b)
                max_len = max(len(before_text_str), len(after_text_str))
                similarity = common_chars / max_len if max_len > 0 else 1.0
            
            results['ocr_similarity'] = similarity
            results['text_before_length'] = len(before_text_str)
            results['text_after_length'] = len(after_text_str)
            results['text_degradation'] = 1.0 - similarity
            
        else:
            logger.warning("EasyOCR not available for OCR analysis")
            results = {'ocr_similarity': 0.0, 'text_degradation': 0.0}
            
    except Exception as e:
        logger.error(f"OCR analysis failed: {e}")
        results = {'ocr_similarity': 0.0, 'text_degradation': 0.0}
    
    return results


def layout_structure_analysis(img1: np.ndarray, img2: np.ndarray) -> Dict[str, float]:
    """Analyze structural layout changes between images."""
    try:
        # Ensure images are same size first
        if img1.shape != img2.shape:
            from PIL import Image
            pil1 = Image.fromarray(img1)
            pil2 = Image.fromarray(img2)
            
            # Resize to smaller dimensions
            target_size = (min(img1.shape[1], img2.shape[1]), 
                          min(img1.shape[0], img2.shape[0]))
            pil1 = pil1.resize(target_size)
            pil2 = pil2.resize(target_size)
            
            img1 = np.array(pil1)
            img2 = np.array(pil2)
        
        # Convert to grayscale
        if len(img1.shape) == 3:
            gray1 = np.mean(img1, axis=2)
            gray2 = np.mean(img2, axis=2)
        else:
            gray1 = img1
            gray2 = img2
        
        # Edge detection for layout analysis
        if is_available("cv2"):
            import cv2
            edges1 = cv2.Canny(gray1.astype(np.uint8), 50, 150)
            edges2 = cv2.Canny(gray2.astype(np.uint8), 50, 150)
        else:
            # Simple gradient-based edge detection
            gx1 = np.gradient(gray1, axis=1)
            gy1 = np.gradient(gray1, axis=0)
            edges1 = np.sqrt(gx1**2 + gy1**2)
            
            gx2 = np.gradient(gray2, axis=1)
            gy2 = np.gradient(gray2, axis=0)
            edges2 = np.sqrt(gx2**2 + gy2**2)
            
            # Threshold to binary
            edges1 = (edges1 > np.percentile(edges1, 90)).astype(np.uint8) * 255
            edges2 = (edges2 > np.percentile(edges2, 90)).astype(np.uint8) * 255
        
        # Calculate edge similarity
        edge_diff = np.abs(edges1.astype(float) - edges2.astype(float))
        edge_similarity = 1.0 - (np.mean(edge_diff) / 255.0)
        
        # Block-based layout analysis
        h, w = gray1.shape
        block_size = min(h, w) // 8  # 8x8 grid
        
        layout_changes = 0
        total_blocks = 0
        
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block1 = gray1[i:i+block_size, j:j+block_size]
                block2 = gray2[i:i+block_size, j:j+block_size]
                
                # Compare block statistics
                mean_diff = abs(np.mean(block1) - np.mean(block2))
                std_diff = abs(np.std(block1) - np.std(block2))
                
                if mean_diff > 10 or std_diff > 5:  # Threshold for significant change
                    layout_changes += 1
                total_blocks += 1
        
        layout_preservation = 1.0 - (layout_changes / total_blocks) if total_blocks > 0 else 1.0
        
        return {
            'edge_similarity': float(edge_similarity),
            'layout_preservation': float(layout_preservation),
            'structural_distortion': float(1.0 - layout_preservation)
        }
        
    except Exception as e:
        logger.error(f"Layout analysis failed: {e}")
        return {'edge_similarity': 0.0, 'layout_preservation': 1.0, 'structural_distortion': 0.0}


def comprehensive_image_evaluation(before_path: str, after_path: str) -> Dict:
    """Comprehensive evaluation for image-heavy PDFs."""
    logger.info(f"Starting image-based evaluation: {before_path} vs {after_path}")
    
    try:
        # Extract images from both PDFs with metadata
        before_images = extract_images_from_pdf(before_path)
        after_images = extract_images_from_pdf(after_path)
        
        if not before_images or not after_images:
            logger.error("Failed to extract images from PDFs")
            return {"error": "Failed to extract images"}
        
        logger.info(f"Extracted {len(before_images)} before images and {len(after_images)} after images")
        
        results = {
            "before_image_count": len(before_images),
            "after_image_count": len(after_images),
            "pages": [],
            "overall_metrics": {
                "avg_visual_similarity": 0.0,
                "avg_ocr_degradation": 0.0,
                "avg_layout_preservation": 0.0,
                "avg_ai_description_degradation": 0.0,
                "overall_obfuscation_score": 0.0
            }
        }
        
        # Comprehensive AI description analysis for embedded images
        comprehensive_ai_results = comprehensive_ai_description_analysis(before_images, after_images)
        results["ai_description_analysis"] = comprehensive_ai_results
        
        # Process full page comparisons for traditional metrics
        before_pages = [img for img in before_images if img['type'] == 'full_page']
        after_pages = [img for img in after_images if img['type'] == 'full_page']
        
        min_pages = min(len(before_pages), len(after_pages))
        results["image_count"] = min_pages
        
        total_visual_sim = 0.0
        total_ocr_deg = 0.0
        total_layout_pres = 0.0
        
        for i in range(min_pages):
            logger.info(f"Analyzing page {i+1}/{min_pages}")
            
            before_img = before_pages[i]['image']  # Extract actual numpy array
            after_img = after_pages[i]['image']   # Extract actual numpy array
            
            # Visual similarity analysis
            visual_metrics = visual_similarity_metrics(before_img, after_img)
            
            # OCR degradation analysis  
            ocr_metrics = ocr_degradation_analysis(before_img, after_img)
            
            # Layout structure analysis
            layout_metrics = layout_structure_analysis(before_img, after_img)
            
            page_result = {
                "page": i + 1,
                "visual_metrics": visual_metrics,
                "ocr_metrics": ocr_metrics,
                "layout_metrics": layout_metrics
            }
            
            results["pages"].append(page_result)
            
            # Accumulate for averages
            total_visual_sim += visual_metrics.get('ssim', 0.0)
            total_ocr_deg += ocr_metrics.get('text_degradation', 0.0)
            total_layout_pres += layout_metrics.get('layout_preservation', 1.0)
        
        # Calculate overall metrics
        if min_pages > 0:
            results["overall_metrics"]["avg_visual_similarity"] = total_visual_sim / min_pages
            results["overall_metrics"]["avg_ocr_degradation"] = total_ocr_deg / min_pages
            results["overall_metrics"]["avg_layout_preservation"] = total_layout_pres / min_pages
            
        # Use comprehensive AI analysis result
        ai_degradation = comprehensive_ai_results.get('overall_degradation', 0.0)
        results["overall_metrics"]["avg_ai_description_degradation"] = ai_degradation
        
        # Enhanced obfuscation effectiveness score including AI description
        # Higher score means better obfuscation (lower similarity, higher degradation)
        if min_pages > 0:
            obf_score = (
                (1.0 - results["overall_metrics"]["avg_visual_similarity"]) * 0.3 +
                results["overall_metrics"]["avg_ocr_degradation"] * 0.3 +
                results["overall_metrics"]["avg_ai_description_degradation"] * 0.3 +
                (1.0 - results["overall_metrics"]["avg_layout_preservation"]) * 0.1
            )
            results["overall_metrics"]["overall_obfuscation_score"] = obf_score
        
        logger.info("Image-based evaluation completed successfully")
        return results
        
    except Exception as e:
        logger.error(f"Image evaluation failed: {e}")
        return {"error": str(e)}
