"""
PDF Obfuscator - Educational/Research Use Only

ETHICAL DISCLAIMER: This CLI provides commands to convert PDFs with obfuscation 
techniques and evaluate changes. It is intended solely for legitimate protection, 
education, and research — not for misuse such as fraud, evidence tampering, or 
censorship evasion.

PURPOSE: To prevent unauthorized AI learning and indiscriminate automated processing 
of documents while maintaining human readability.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import pipeline
from .utils import Config, configure_logging, doctor as doctor_fn

def _build_parser() -> argparse.ArgumentParser:
    """Build command line argument parser."""
    p = argparse.ArgumentParser(
        prog="pdf-obfuscator", 
        description="PDF Obfuscation and Evaluation (educational/research)"
    )
    sub = p.add_subparsers(dest="command", required=True)

    # convert command
    c = sub.add_parser("convert", help="Convert/obfuscate a PDF")
    c.add_argument("--input", required=True, type=Path, help="Input PDF path")
    c.add_argument("--output", required=True, type=Path, help="Output PDF path")
    c.add_argument("--preset", choices=["mild", "medium"], default="medium", 
                   help="Obfuscation strength preset")
    c.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    c.add_argument("--dpi", type=int, default=360, help="DPI for rasterization (default: 360)")
    c.add_argument("--max-shift-pt", type=float, help="Maximum shift in points (overrides preset)")
    c.add_argument("--no-layout-jitter", action="store_true", 
                   help="Disable layout jitter (keep original positioning)")
    c.add_argument("--keep-vector-text", action="store_true", 
                   help="Preserve vector text instead of rasterizing")
    c.add_argument("--debug-dumps", action="store_true", 
                   help="Write debug snapshots during processing")

    # eval command  
    e = sub.add_parser("eval", help="Evaluate semantic change between two PDFs")
    e.add_argument("--before", required=True, type=Path, help="Original PDF path")
    e.add_argument("--after", required=True, type=Path, help="Converted PDF path")
    e.add_argument("--qa-questions", type=int, default=10, 
                   help="Number of QA questions to generate (default: 10)")
    e.add_argument("--ocr", choices=["none", "easyocr", "tesseract"], default="none",
                   help="OCR engine for additional evaluation")

    # doctor command
    sub.add_parser("doctor", help="Check environment and dependencies")

    return p


def _preset_to_params(preset: str) -> dict:
    """Convert preset name to parameter dictionary."""
    presets = {
        "mild": {
            "max_shift_pt": 0.4,
            "blur_sigma_range": (0.12, 0.25),
            "jpeg_quality_range": (88, 92),
            "elastic_alpha_range": (0.4, 1.0),
            "dot_alpha_range": (0.015, 0.03),
        },
        "medium": {
            "max_shift_pt": 0.7,
            "blur_sigma_range": (0.25, 0.45),  # Increased blur
            "jpeg_quality_range": (75, 85),    # Lower quality  
            "elastic_alpha_range": (1.0, 2.5), # More distortion
            "dot_alpha_range": (0.03, 0.06),   # More dots
        },
        "strong": {
            "max_shift_pt": 1.0,
            "blur_sigma_range": (0.4, 0.7),
            "jpeg_quality_range": (65, 80),
            "elastic_alpha_range": (2.0, 4.0),
            "dot_alpha_range": (0.05, 0.08),
        }
    }
    return presets.get(preset, presets["medium"])


def main(argv: list[str] | None = None) -> int:
    """Main entry point."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    
    # Configure logging
    configure_logging()

    try:
        if args.command == "convert":
            # Build configuration
            preset_params = _preset_to_params(args.preset)
            
            # Override with command line arguments if provided
            if args.max_shift_pt is not None:
                preset_params["max_shift_pt"] = args.max_shift_pt
            
            # Handle layout jitter flag
            if args.no_layout_jitter:
                preset_params["max_shift_pt"] = 0.0
            
            cfg = Config(
                seed=args.seed,
                keep_vector_text=bool(args.keep_vector_text),
                debug_dumps=bool(args.debug_dumps),
                dpi=args.dpi,
                safe_mode=True,
                **preset_params,
            )
            
            pipeline.run_convert(args.input, args.output, cfg)
            print(f"✓ Conversion completed: {args.output}")
            return 0

        elif args.command == "eval":
            cfg = Config(
                seed=getattr(args, 'seed', 42),
                qa_questions=int(args.qa_questions),
                dpi=360,
                safe_mode=True,
            )
            
            result = pipeline.run_eval(args.before, args.after, cfg)
            
            # Print results in a nice format
            print("\n=== PDF Obfuscation Evaluation Results ===")
            print(f"Before: {args.before}")
            print(f"After:  {args.after}")
            print()
            
            # Text extraction similarity
            if "text_extraction_similarity" in result:
                sim = result["text_extraction_similarity"]
                print(f"Text Extraction Similarity:")
                print(f"  ROUGE-L: {sim.get('rouge_l', 0):.3f}")
                print(f"  Fuzzy:   {sim.get('fuzz', 0):.3f}")
                print()
            
            # Perplexity
            if "ppl_before" in result and "ppl_after" in result:
                ppl_before = result.get("ppl_before", 0)
                ppl_after = result.get("ppl_after", 0)
                ppl_increase = result.get("ppl_increase", 0)
                print(f"GPT-2 Perplexity:")
                print(f"  Before: {ppl_before:.2f}")
                print(f"  After:  {ppl_after:.2f}")
                print(f"  Increase: {ppl_increase:.2f}x")
                print()
            
            # QA accuracy
            if "qa_acc_before" in result and "qa_acc_after" in result:
                qa_before = result.get("qa_acc_before", 0)
                qa_after = result.get("qa_acc_after", 0)
                qa_degradation = result.get("qa_degradation", 0)
                qa_count = result.get("qa_items_count", 0)
                print(f"QA Accuracy ({qa_count} questions):")
                print(f"  Before: {qa_before:.3f}")
                print(f"  After:  {qa_after:.3f}")
                print(f"  Degradation: {qa_degradation:.3f}")
                print()
            
            # Text length
            if "text_length_before" in result and "text_length_after" in result:
                len_before = result.get("text_length_before", 0)
                len_after = result.get("text_length_after", 0)
                len_ratio = result.get("text_length_ratio", 0)
                print(f"Text Length:")
                print(f"  Before: {len_before} chars")
                print(f"  After:  {len_after} chars")
                print(f"  Ratio:  {len_ratio:.3f}")
                print()
            
            # OCR results
            if "ocr" in result and result["ocr"]:
                print("OCR Evaluation:")
                for engine, ocr_result in result["ocr"].items():
                    if "similarity" in ocr_result:
                        print(f"  {engine}: {ocr_result['similarity']:.3f}")
                print()
            
            # Image-based evaluation results
            if "image_evaluation" in result and "error" not in result["image_evaluation"]:
                img_eval = result["image_evaluation"]
                print("Image-Based Evaluation:")
                
                if "overall_metrics" in img_eval:
                    metrics = img_eval["overall_metrics"]
                    print(f"  Visual Similarity: {metrics.get('avg_visual_similarity', 0):.3f}")
                    print(f"  OCR Degradation: {metrics.get('avg_ocr_degradation', 0):.3f}")
                    print(f"  AI Description Degradation: {metrics.get('avg_ai_description_degradation', 0):.3f}")
                    print(f"  Layout Preservation: {metrics.get('avg_layout_preservation', 1):.3f}")
                    print(f"  Obfuscation Score: {metrics.get('overall_obfuscation_score', 0):.3f}")
                
                print(f"  Pages Analyzed: {img_eval.get('image_count', 0)}")
                
                # Show comprehensive AI description analysis
                if "ai_description_analysis" in img_eval:
                    ai_analysis = img_eval["ai_description_analysis"]
                    print(f"  AI Analysis Method: {ai_analysis.get('method', 'Unknown')}")
                    print(f"  Total Images: {ai_analysis.get('total_images', 0)}")
                    print(f"  Analyzed Images: {ai_analysis.get('analyzed_images', 0)}")
                    
                    if "individual_results" in ai_analysis:
                        for i, individual in enumerate(ai_analysis["individual_results"]):
                            if "description_before" in individual and "description_after" in individual:
                                print(f"  Image {i+1}:")
                                print(f"    Before: {individual['description_before']}")
                                print(f"    After:  {individual['description_after']}")
                                print(f"    Similarity: {individual.get('description_similarity', 0):.3f}")
                                print(f"    Degradation: {individual.get('description_degradation', 0):.3f}")
                
                # Show AI descriptions for first page if available (legacy support)
                elif "pages" in img_eval and len(img_eval["pages"]) > 0:
                    first_page = img_eval["pages"][0]
                    if "ai_description_metrics" in first_page:
                        ai_desc = first_page["ai_description_metrics"]
                        if "description_before" in ai_desc and "description_after" in ai_desc:
                            print(f"  AI Description Before: {ai_desc['description_before']}")
                            print(f"  AI Description After: {ai_desc['description_after']}")
                            print(f"  Description Similarity: {ai_desc.get('description_similarity', 0):.3f}")
                
                print()
            
            # Full JSON output
            print("=== Full JSON Results ===")
            print(json.dumps(result, indent=2, sort_keys=True))
            
            return 0

        elif args.command == "doctor":
            doctor_fn()
            return 0

        else:
            parser.error("unknown command")
            return 2
            
    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

