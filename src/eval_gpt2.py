"""
GPT-2 Based Evaluation - Educational/Research Use Only

ETHICAL DISCLAIMER: This code is intended for educational, research, and legitimate 
document protection purposes only. Do not use for illegal activities.
"""

from __future__ import annotations

import logging
import re
import math
from pathlib import Path
from typing import Dict, List
import difflib
import torch
import numpy as np
from rapidfuzz import fuzz as rapidfuzz_fuzz

from .utils import is_available, logger, set_global_seeds
from . import pdf_io

log = logger(__name__)


def extract_text_all_pages(path: str) -> str:
    """Extract all text from PDF for evaluation."""
    return pdf_io.extract_text_all_pages(path)


def rouge_l(a: str, b: str) -> float:
    """Calculate ROUGE-L score using LCS."""
    if not a or not b:
        return 0.0
    
    # Simple LCS implementation
    lines_a = a.split('\n')
    lines_b = b.split('\n')
    
    matcher = difflib.SequenceMatcher(None, lines_a, lines_b)
    matches = matcher.get_matching_blocks()
    
    # Calculate LCS length
    lcs_length = sum(match.size for match in matches)
    
    # ROUGE-L precision and recall
    if len(lines_a) == 0:
        precision = 0.0
    else:
        precision = lcs_length / len(lines_a)
    
    if len(lines_b) == 0:
        recall = 0.0
    else:
        recall = lcs_length / len(lines_b)
    
    # F1 score
    if precision + recall == 0:
        return 0.0
    
    return 2 * precision * recall / (precision + recall)


def perplexity_gpt2(text: str) -> float:
    """Calculate perplexity using GPT-2."""
    if not is_available("transformers") or not is_available("torch"):
        log.warning("transformers or torch not available, returning dummy perplexity")
        return 100.0
    
    try:
        import torch
        from transformers import GPT2LMHeadModel, GPT2Tokenizer
        
        # Load model and tokenizer
        model_name = "gpt2"
        tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        model = GPT2LMHeadModel.from_pretrained(model_name)
        
        # Set to evaluation mode
        model.eval()
        
        # Add padding token if not present
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Tokenize text
        encodings = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
        
        # Calculate perplexity
        with torch.no_grad():
            outputs = model(**encodings, labels=encodings["input_ids"])
            loss = outputs.loss
            perplexity = torch.exp(loss).item()
        
        return perplexity
        
    except Exception as e:
        log.error(f"Error calculating perplexity: {e}")
        return 100.0


def auto_qa_set_from_text(text: str, k: int) -> List[Dict]:
    """Generate automatic QA pairs from text."""
    if not text or k <= 0:
        return []
    
    qa_pairs = []
    
    # Better text cleaning and sentence splitting
    clean_text = ' '.join(text.split())  # Normalize whitespace
    sentences = re.split(r'[.!?]\s+', clean_text)
    
    # Extract specific patterns
    number_pattern = r'\b\d+(?:\.\d+)?\b'
    date_pattern = r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b'
    
    # Look for specific information
    for sentence in sentences:
        sentence = sentence.strip()
        if len(sentence) < 15:
            continue
        
        sentence_lower = sentence.lower()
        
        # Document ID
        if "document id" in sentence_lower:
            # Look for ID pattern after "document id:"
            id_match = re.search(r'document id:?\s*(\d+)', sentence_lower)
            if id_match:
                qa_pairs.append({
                    "question": "What is the document ID mentioned in the document?",
                    "answer": id_match.group(1),
                    "type": "number"
                })
            else:
                numbers = re.findall(number_pattern, sentence)
                if numbers:
                    qa_pairs.append({
                        "question": "What is the document ID mentioned in the document?",
                        "answer": numbers[-1],  # Take last number, more likely to be ID
                        "type": "number"
                    })
        
        # Processing time  
        elif "processing time" in sentence_lower:
            numbers = re.findall(r'\d+\.?\d*', sentence)
            if numbers:
                qa_pairs.append({
                    "question": "What is the processing time in seconds?",
                    "answer": numbers[0],
                    "type": "number"
                })
        
        # Success rate
        elif "success rate" in sentence_lower:
            numbers = re.findall(r'\d+\.?\d*', sentence)
            if numbers:
                qa_pairs.append({
                    "question": "What is the success rate percentage?",
                    "answer": numbers[0],
                    "type": "number"
                })
        
        # Error count
        elif "error count" in sentence_lower:
            numbers = re.findall(number_pattern, sentence)
            if numbers:
                qa_pairs.append({
                    "question": "How many errors are reported?",
                    "answer": numbers[0],
                    "type": "number"
                })
        
        # Total files
        elif "total files" in sentence_lower:
            numbers = re.findall(r'\d+,?\d*', sentence)
            if numbers:
                clean_number = numbers[-1].replace(',', '')
                qa_pairs.append({
                    "question": "What is the total number of files?",
                    "answer": clean_number,
                    "type": "number"
                })
        
        # Dates
        elif any(date_word in sentence_lower for date_word in ["project start", "deadline", "milestone"]):
            dates = re.findall(date_pattern, sentence)
            if dates:
                qa_pairs.append({
                    "question": "What date is mentioned for the project milestone/deadline?",
                    "answer": dates[0],
                    "type": "date"
                })
        
        if len(qa_pairs) >= k:
            break
    
    # Add some keyword-based questions if we need more
    while len(qa_pairs) < k:
        # Look for version numbers
        version_match = re.search(r'version:?\s*(\d+\.\d+)', clean_text.lower())
        if version_match and not any("version" in qa["question"].lower() for qa in qa_pairs):
            qa_pairs.append({
                "question": "What is the version number?",
                "answer": version_match.group(1),
                "type": "number"
            })
            continue
        
        # Look for specific prices in table
        price_matches = re.findall(r'\$(\d+\.\d+)', clean_text)
        if price_matches and not any("price" in qa["question"].lower() for qa in qa_pairs):
            qa_pairs.append({
                "question": "What is one of the prices mentioned in the table?",
                "answer": price_matches[0],
                "type": "number"
            })
            continue
        
        # Look for quantities
        if "quantity" in clean_text.lower():
            qty_matches = re.findall(r'(\d+)\s+\|\s+\$', clean_text)
            if qty_matches and not any("quantity" in qa["question"].lower() for qa in qa_pairs):
                qa_pairs.append({
                    "question": "What is one of the quantities mentioned in the table?",
                    "answer": qty_matches[0],
                    "type": "number"
                })
                continue
        
        # Look for years
        year_matches = re.findall(r'\b(20\d{2})\b', clean_text)
        if year_matches and not any("year" in qa["question"].lower() for qa in qa_pairs):
            qa_pairs.append({
                "question": "What year is mentioned in the document?",
                "answer": year_matches[0],
                "type": "date"
            })
            continue
        
        # Generic content question
        if not any("content" in qa["question"].lower() for qa in qa_pairs):
            qa_pairs.append({
                "question": "What type of content does the document contain besides numbers and dates?",
                "answer": "text",
                "type": "keyword"
            })
            continue
        
        break  # If we can't find more, stop
    
    return qa_pairs[:k]


def simple_completion_gpt2(prompt, model, tokenizer, max_new_tokens=10):
    """Generate simple completion using GPT-2."""
    try:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            outputs = model.generate(
                inputs["input_ids"],
                max_new_tokens=max_new_tokens,
                temperature=0.1,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Extract only the new tokens
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        completion = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        
        # Clean up completion (stop at newline or punctuation)
        completion = completion.split('\n')[0]
        completion = completion.split('.')[0]
        completion = completion.split(',')[0]
        
        return completion.strip()
    except Exception as e:
        logger.warning(f"GPT-2 completion failed: {e}")
        return ""


def qa_accuracy_gpt2(text, qa_items, model, tokenizer):
    """Calculate QA accuracy using GPT-2 completion probabilities."""
    if not qa_items:
        return 0.0
    
    correct = 0
    total = len(qa_items)
    
    for item in qa_items:
        question = item["question"]
        correct_answer = item["answer"]
        
        # Create context-aware prompt
        context_prompt = f"Document: {text[:500]}...\n\nQuestion: {question}\nAnswer:"
        
        # Get GPT-2 completion
        predicted_answer = simple_completion_gpt2(context_prompt, model, tokenizer)
        
        # Enhanced answer validation
        predicted_clean = predicted_answer.lower().strip()
        correct_clean = correct_answer.lower().strip()
        
        # Multiple matching strategies
        exact_match = predicted_clean == correct_clean
        fuzzy_match = rapidfuzz_fuzz.ratio(predicted_clean, correct_clean) / 100.0 > 0.8
        contains_match = correct_clean in predicted_clean or predicted_clean in correct_clean
        
        # For numerical answers, try exact extraction
        if correct_answer.replace('.', '').replace(',', '').isdigit():
            import re
            pred_numbers = re.findall(r'\d+(?:\.\d+)?', predicted_answer)
            correct_numbers = re.findall(r'\d+(?:\.\d+)?', correct_answer)
            number_match = any(pn in correct_numbers for pn in pred_numbers)
            if number_match:
                correct += 1
                continue
        
        # Score based on best match
        if exact_match or fuzzy_match or contains_match:
            correct += 1
            
    return correct / total if total > 0 else 0.0


def _string_similarity(s1: str, s2: str) -> float:
    """Calculate simple string similarity."""
    if not s1 or not s2:
        return 0.0
    
    # Simple character-level similarity
    s1, s2 = s1.lower(), s2.lower()
    if s1 == s2:
        return 1.0
    
    # Levenshtein-like similarity
    import difflib
    return difflib.SequenceMatcher(None, s1, s2).ratio()


def evaluate(before_path: str, after_path: str, qa_k: int = 10) -> Dict:
    """Comprehensive evaluation of before/after PDF changes."""
    log.info(f"Evaluating: {before_path} vs {after_path}")
    
    try:
        # Extract text from both PDFs
        text_before = extract_text_all_pages(before_path)
        text_after = extract_text_all_pages(after_path)
        
        log.info(f"Text before: {len(text_before)} chars")
        log.info(f"Text after: {len(text_after)} chars")
        
        # If after text is empty or very short, try OCR
        if len(text_after) < 50:
            log.info("After text is very short, attempting OCR extraction...")
            ocr_text = _extract_text_via_ocr(after_path)
            if ocr_text and len(ocr_text) > len(text_after):
                log.info(f"OCR extracted {len(ocr_text)} chars, using for evaluation")
                text_after = ocr_text
        
        # Text extraction similarity
        if text_before and text_after:
            try:
                import rapidfuzz
                fuzz_score = rapidfuzz.fuzz.partial_ratio(text_before, text_after) / 100.0
            except ImportError:
                log.warning("rapidfuzz not available, using simple similarity")
                fuzz_score = _simple_similarity(text_before, text_after)
        else:
            fuzz_score = 0.0
        
        rouge_score = rouge_l(text_before, text_after)
        
        # GPT-2 perplexity
        ppl_before = perplexity_gpt2(text_before) if text_before else 0.0
        ppl_after = perplexity_gpt2(text_after) if text_after else 0.0
        
        # Load GPT-2 model for QA evaluation  
        if not is_available("transformers") or not is_available("torch"):
            log.warning("transformers or torch not available, skipping QA evaluation")
            qa_acc_before = 0.0
            qa_acc_after = 0.0
        else:
            try:
                from transformers import GPT2LMHeadModel, GPT2Tokenizer
                tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
                model = GPT2LMHeadModel.from_pretrained("gpt2")
                
                # QA accuracy
                qa_items = auto_qa_set_from_text(text_before, qa_k)
                qa_acc_before = qa_accuracy_gpt2(text_before, qa_items, model, tokenizer)
                qa_acc_after = qa_accuracy_gpt2(text_after, qa_items, model, tokenizer)
            except Exception as e:
                log.warning(f"QA evaluation failed: {e}")
                qa_acc_before = 0.0
                qa_acc_after = 0.0
        
        # Determine evaluation strategy based on text content
        is_text_heavy = len(text_before) > 200  # Threshold for text-heavy vs image-heavy
        
        # OCR evaluation (optional)
        ocr_results = _evaluate_ocr_if_available(before_path, after_path)
        
        result = {
            "text_extraction_similarity": {
                "rouge_l": rouge_score,
                "fuzz": fuzz_score
            },
            "ppl_before": ppl_before,
            "ppl_after": ppl_after,
            "ppl_increase": (ppl_after / ppl_before) if ppl_before > 0 else 0.0,
            "qa_acc_before": qa_acc_before,
            "qa_acc_after": qa_acc_after,
            "qa_degradation": qa_acc_before - qa_acc_after,
            "qa_items_count": len(qa_items),
            "text_length_before": len(text_before),
            "text_length_after": len(text_after),
            "text_length_ratio": len(text_after) / len(text_before) if text_before else 0.0,
            "evaluation_method": "OCR" if len(extract_text_all_pages(after_path)) < 50 else "direct",
            "is_text_heavy": is_text_heavy
        }
        
        # Add image-based evaluation for image-heavy documents
        if not is_text_heavy:
            log.info("Document appears to be image-heavy, running image-based evaluation...")
            try:
                from .eval_image import comprehensive_image_evaluation
                image_results = comprehensive_image_evaluation(before_path, after_path)
                result["image_evaluation"] = image_results
                result["evaluation_method"] = "Image-based"
            except Exception as e:
                log.warning(f"Image evaluation failed: {e}")
                result["image_evaluation"] = {"error": str(e)}
        
        if ocr_results:
            result["ocr"] = ocr_results
        
        return result
        
    except Exception as e:
        log.error(f"Evaluation failed: {e}")
        return {
            "error": str(e),
            "text_extraction_similarity": {"rouge_l": 0.0, "fuzz": 0.0},
            "ppl_before": 0.0,
            "ppl_after": 0.0,
            "qa_acc_before": 0.0,
            "qa_acc_after": 0.0,
        }


def _extract_text_via_ocr(pdf_path: str) -> str:
    """Extract text from PDF using OCR as fallback."""
    try:
        # Try EasyOCR first
        if is_available("easyocr"):
            import easyocr
            reader = easyocr.Reader(['en'], verbose=False)
            
            doc = pdf_io.load_document(pdf_path)
            if doc.page_count > 0:
                img = pdf_io.render_page_to_image(doc[0], dpi=200)
                
                # Convert PIL image to numpy array for EasyOCR
                import numpy as np
                img_array = np.array(img)
                
                results = reader.readtext(img_array)
                text = " ".join([result[1] for result in results])
                doc.close()
                return text
        
        # Fallback to pytesseract
        if is_available("pytesseract"):
            import pytesseract
            
            doc = pdf_io.load_document(pdf_path)
            if doc.page_count > 0:
                img = pdf_io.render_page_to_image(doc[0], dpi=200)
                text = pytesseract.image_to_string(img)
                doc.close()
                return text
        
        log.warning("No OCR engines available")
        return ""
        
    except Exception as e:
        log.warning(f"OCR extraction failed: {e}")
        return ""


def _simple_similarity(a: str, b: str) -> float:
    """Simple similarity metric when rapidfuzz is not available."""
    if not a or not b:
        return 0.0
    
    # Use difflib for basic similarity
    return difflib.SequenceMatcher(None, a, b).ratio()


def _evaluate_ocr_if_available(before_path: str, after_path: str) -> Dict:
    """Evaluate OCR if libraries are available."""
    ocr_results = {}
    
    # Try EasyOCR
    if is_available("easyocr"):
        try:
            ocr_results["easyocr"] = _ocr_evaluate_easyocr(before_path, after_path)
        except Exception as e:
            log.warning(f"EasyOCR evaluation failed: {e}")
    
    # Try Pytesseract
    if is_available("pytesseract"):
        try:
            ocr_results["pytesseract"] = _ocr_evaluate_pytesseract(before_path, after_path)
        except Exception as e:
            log.warning(f"Pytesseract evaluation failed: {e}")
    
    return ocr_results


def _ocr_evaluate_easyocr(before_path: str, after_path: str) -> Dict:
    """Evaluate using EasyOCR."""
    import easyocr
    import numpy as np
    
    reader = easyocr.Reader(['en'], verbose=False)
    
    # Read both PDFs (convert first page to image)
    before_doc = pdf_io.load_document(before_path)
    after_doc = pdf_io.load_document(after_path)
    
    if before_doc.page_count > 0 and after_doc.page_count > 0:
        before_img = pdf_io.render_page_to_image(before_doc[0], dpi=200)
        after_img = pdf_io.render_page_to_image(after_doc[0], dpi=200)
        
        # Convert PIL images to numpy arrays
        before_array = np.array(before_img)
        after_array = np.array(after_img)
        
        # OCR both images
        before_results = reader.readtext(before_array)
        after_results = reader.readtext(after_array)
        
        before_text = " ".join([item[1] for item in before_results])
        after_text = " ".join([item[1] for item in after_results])
        
        # Calculate similarity
        similarity = _simple_similarity(before_text, after_text)
        
        before_doc.close()
        after_doc.close()
        
        return {
            "text_before": before_text,
            "text_after": after_text,
            "similarity": similarity,
        }
    
    return {"error": "No pages to process"}


def _ocr_evaluate_pytesseract(before_path: str, after_path: str) -> Dict:
    """Evaluate using Pytesseract."""
    import pytesseract
    
    # Read both PDFs (convert first page to image)
    before_doc = pdf_io.load_document(before_path)
    after_doc = pdf_io.load_document(after_path)
    
    if before_doc.page_count > 0 and after_doc.page_count > 0:
        before_img = pdf_io.render_page_to_image(before_doc[0], dpi=200)
        after_img = pdf_io.render_page_to_image(after_doc[0], dpi=200)
        
        # OCR both images
        before_text = pytesseract.image_to_string(before_img)
        after_text = pytesseract.image_to_string(after_img)
        
        # Calculate similarity
        similarity = _simple_similarity(before_text, after_text)
        
        return {
            "text_before": before_text,
            "text_after": after_text,
            "similarity": similarity,
        }
    
    return {"error": "No pages to process"}

