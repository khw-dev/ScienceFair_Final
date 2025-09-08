# PDF Obfuscation and Evaluation (Educational/Research)

**ETHICAL DISCLAIMER**: This software is intended for educational, research, and legitimate document protection purposes only. It aims to prevent unauthorized AI learning and indiscriminate automated processing. Use for illegal purposes (fraud, evidence tampering, censorship evasion, etc.) is strictly prohibited.

## Purpose

Generate human-readable PDFs that are harder for AI to parse accurately while maintaining visual fidelity for human readers. Includes comprehensive evaluation harness using GPT-2 and other metrics.

## Features

- **Text Obfuscation**: Rasterizes vector text with micro-distortions (geometric warping, blur, compression artifacts, dot overlays)
- **Image Processing**: Subtle color modulation, noise injection, micro-scrambling, optical distortion
- **Layout Disturbance**: Micro-jitter of bounding boxes, spacing variations, invisible layout markers
- **Smart Evaluation**:
  - **Text-Heavy PDFs**: GPT-2 perplexity analysis, QA accuracy degradation, text extraction similarity
  - **Image-Heavy PDFs**: Visual similarity metrics (SSIM, PSNR, MSE), OCR degradation analysis, layout structure comparison
  - **Adaptive Detection**: Automatically detects document type and applies appropriate evaluation strategy
- **Reproducibility**: Deterministic results with seed control
- **Safety**: Conservative settings for tables/formulas, fallback processing for error handling

## Quick Start

```bash
# Create virtual environment
uv venv

# Install dependencies
uv pip install -e .

# Check environment
uv run python -m src.main doctor

# Convert PDF (basic)
uv run python -m src.main convert --input tests/sample.pdf --output out.pdf --preset medium --seed 42

# Evaluate changes
uv run python -m src.main eval --before tests/sample.pdf --after out.pdf --qa-questions 10
```

## Installation

### Requirements

- Python 3.13+
- uv package manager

### Core Dependencies

- `pymupdf` - PDF parsing and rendering
- `pillow` - Image processing
- `numpy` - Numerical operations
- `rapidfuzz` - Text similarity
- `transformers` - GPT-2 model
- `torch` - Neural network inference
- `easyocr` - Optical character recognition
- `scikit-image` - Advanced image analysis (SSIM, etc.)
- `torch` - Neural network inference
- `reportlab` - PDF composition

### Optional Dependencies

- `easyocr` - OCR evaluation
- `pytesseract` - Alternative OCR

## CLI Reference

### Convert Command

```bash
uv run python -m src.main convert [OPTIONS]
```

**Required:**

- `--input PATH` - Input PDF file
- `--output PATH` - Output PDF file

**Optional:**

- `--preset {mild,medium}` - Obfuscation strength (default: medium)
- `--seed INT` - Random seed for reproducibility (default: 42)
- `--dpi INT` - Rasterization DPI (default: 360)
- `--max-shift-pt FLOAT` - Override maximum position shift in points
- `--no-layout-jitter` - Disable layout position variations
- `--keep-vector-text` - Preserve original vector text (accessibility mode)
- `--debug-dumps` - Save debug images during processing

### Eval Command

```bash
uv run python -m src.main eval [OPTIONS]
```

**Required:**

- `--before PATH` - Original PDF file
- `--after PATH` - Obfuscated PDF file

**Optional:**

- `--qa-questions INT` - Number of QA pairs to generate (default: 10)
- `--ocr {none,easyocr,tesseract}` - OCR engine for evaluation (default: none)

### Doctor Command

```bash
uv run python -m src.main doctor
```

Checks environment and dependency availability.

## Presets

### Mild

- Max shift: 0.4pt
- Blur: 0.12-0.25σ
- JPEG quality: 88-92
- Elastic warp: 0.4-1.0px
- Dot overlay: 1.5-3% alpha

### Medium (Default)

- Max shift: 0.7pt
- Blur: 0.15-0.35σ
- JPEG quality: 85-90
- Elastic warp: 0.5-1.5px
- Dot overlay: 2-4% alpha

## Evaluation Metrics

The evaluation system provides comprehensive assessment with automatic document type detection:

### For Text-Heavy Documents (>200 chars)

#### Text Extraction Similarity

- **ROUGE-L**: Longest common subsequence F1 score
- **Fuzzy Match**: Character-level similarity using rapidfuzz

#### GPT-2 Analysis

- **Perplexity**: Measures text predictability (higher = more obfuscated)
- **QA Accuracy**: Ability to answer questions about content using contextual completion

### For Image-Heavy Documents (≤200 chars)

#### Visual Similarity Analysis

- **SSIM**: Structural Similarity Index (0-1, lower = more obfuscated)
- **PSNR**: Peak Signal-to-Noise Ratio (higher = less degradation)
- **MSE**: Mean Squared Error between pixel values
- **Histogram Similarity**: Color distribution comparison

#### OCR Degradation Analysis

- **Text Recognition**: EasyOCR performance comparison
- **Character Accuracy**: Text similarity before/after obfuscation
- **Length Preservation**: Text extraction completeness

#### AI Image Description Analysis

- **BLIP Model**: Advanced image captioning using Salesforce BLIP model
- **Semantic Understanding**: AI's ability to describe image content
- **Description Comparison**: Text similarity between AI-generated descriptions
- **Fallback Analysis**: Simple visual feature analysis when BLIP unavailable
- **Content Recognition**: Measures AI's semantic understanding degradation

#### Layout Structure Analysis

- **Edge Similarity**: Structural element preservation
- **Block-based Analysis**: Regional change detection
- **Layout Preservation**: Overall document structure maintenance

#### Combined Obfuscation Score

- Weighted combination of visual, OCR, AI description, and layout metrics
- Higher score indicates more effective obfuscation
- Formula: `(1-visual_sim)*0.3 + ocr_degradation*0.3 + ai_desc_degradation*0.3 + (1-layout_preservation)*0.1`

### Optional OCR Evaluation (All Document Types)

- **EasyOCR/Tesseract**: Character error rates on rendered images

## Expected Results

A successful obfuscation should demonstrate:

### For Text-Heavy Documents

- **Visual Quality**: Human-readable at 100% zoom, clear printing
- **Text Extraction Degradation**: ROUGE-L < 0.15, Fuzzy < 0.25
- **Perplexity Increase**: 2x+ increase typical
- **QA Accuracy Reduction**: Measurable decrease in question answering

### For Image-Heavy Documents

- **Visual Similarity**: SSIM 0.8-0.95 (maintains visual quality while introducing distortions)
- **OCR Degradation**: 10-40% reduction in text recognition accuracy
- **AI Description Degradation**: 20-50% semantic understanding reduction (measured via BLIP)
- **Layout Preservation**: 0.85-0.98 (structural integrity maintained)
- **Obfuscation Score**: 0.1-0.4 (balanced effectiveness without destroying readability)

### General Requirements

- **Reproducibility**: Deterministic results with same seed
- **Human Readability**: Documents remain usable for intended human readers
- **File Size**: Reasonable increase (typically 2-5x original)

## Technical Details

### Algorithm Overview

1. **Page Analysis**: Extract text spans and embedded images with PyMuPDF
2. **Text Rasterization**: Convert vector text to 360 DPI images
3. **Micro-Distortions**: Apply elastic warping, blur, compression, dot patterns
4. **Image Processing**: HSV modulation, noise, tile scrambling, optical distortion
5. **Layout Perturbation**: Randomize positions, spacing, add invisible markers
6. **Composition**: Layer processed elements onto background, generate final PDF

### Strength Adaptation

- **Small Text**: Reduced distortion strength (×0.3)
- **Tables/Formulas**: Conservative processing (×0.3)
- **Regular Text**: Full strength processing

### Performance

- **Target**: ~3-5 seconds per A4 page (CPU, 360 DPI)
- **Memory**: Automatic DPI reduction on memory pressure
- **Error Recovery**: Safe mode fallback to simple rasterization

## Development

### Project Structure

```
src/
├── main.py          # CLI interface
├── pipeline.py      # Main processing pipeline
├── pdf_io.py        # PDF I/O operations
├── text_ops.py      # Text obfuscation
├── image_ops.py     # Image processing
├── layout_ops.py    # Layout disturbance
├── compose.py       # PDF composition
├── eval_gpt2.py     # GPT-2 evaluation
└── utils.py         # Utilities and configuration
```

### Testing

Place a sample PDF at `tests/sample.pdf` to test the examples.

## Legal and Ethical Considerations

This tool is developed under government auspices for educational purposes to:

- Protect against unauthorized AI training on sensitive documents
- Prevent indiscriminate automated document processing
- Research AI robustness and document security

**Prohibited Uses:**

- Document fraud or forgery
- Evidence tampering
- Circumventing legitimate document analysis
- Any illegal or harmful activities

## License

Educational/Research use only. See project documentation for full terms.

## Support

For issues or questions regarding legitimate educational/research use, please refer to the project documentation or contact the development team.
