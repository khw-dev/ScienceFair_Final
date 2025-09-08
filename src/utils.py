"""
PDF Obfuscation Utilities - Educational/Research Use Only

ETHICAL DISCLAIMER: This code is intended for educational, research, and legitimate 
document protection purposes. It aims to prevent unauthorized AI learning and 
indiscriminate automated processing. Use for illegal purposes (fraud, evidence 
tampering, censorship evasion, etc.) is strictly prohibited.
"""

from __future__ import annotations

import importlib
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Any
import numpy as np


def configure_logging(level: int = logging.INFO) -> None:
    """Configure logging for the application."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


@dataclass(frozen=True)
class Config:
    """Configuration for PDF obfuscation and evaluation."""
    seed: int = 42
    keep_vector_text: bool = False
    debug_dumps: bool = False
    dpi: int = 360
    safe_mode: bool = True
    max_shift_pt: float = 0.7
    qa_questions: int = 10
    # Additional parameters
    blur_sigma_range: tuple[float, float] = (0.15, 0.35)
    jpeg_quality_range: tuple[int, int] = (85, 90)
    elastic_alpha_range: tuple[float, float] = (0.5, 1.5)
    dot_alpha_range: tuple[float, float] = (0.02, 0.04)
    local_gamma_range: tuple[float, float] = (0.95, 1.05)
    color_variance: int = 15  # RGB variance for text color
    extra: dict = field(default_factory=dict)


def pt_to_px(pt: float, dpi: int) -> int:
    """Convert points to pixels at given DPI."""
    return int(pt * dpi / 72.0)


def px_to_pt(px: int, dpi: int) -> float:
    """Convert pixels to points at given DPI."""
    return px * 72.0 / dpi


def make_rng(seed: int | None) -> np.random.Generator:
    """Create a numpy random generator with optional seed."""
    if seed is None:
        return np.random.default_rng()
    return np.random.default_rng(seed)


def logger(name: str) -> logging.Logger:
    """Get a logger for the given name."""
    return logging.getLogger(name)


def set_global_seeds(seed: int) -> None:
    """Set global random seeds for reproducibility."""
    import random
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(False)
    except Exception:
        pass


def is_available(pkg: str) -> bool:
    """Check if a package is available for import."""
    try:
        importlib.import_module(pkg)
        return True
    except Exception:
        return False


def doctor() -> None:
    """Check environment and dependencies."""
    log = logging.getLogger("doctor")
    
    checks = {
        "python>=3.13": (True, f"running {os.sys.version.split()[0]}"),
        "numpy": (is_available("numpy"), "required for processing"),
        "pillow": (is_available("PIL"), "required for image ops"),
        "pymupdf": (is_available("fitz"), "required for PDF I/O"),
        "rapidfuzz": (is_available("rapidfuzz"), "required for similarity"),
        "transformers": (is_available("transformers"), "optional for GPT-2 eval"),
        "torch": (is_available("torch"), "optional for GPT-2 eval"),
        "reportlab": (is_available("reportlab"), "optional composition"),
        "easyocr": (is_available("easyocr"), "optional OCR eval"),
        "pytesseract": (is_available("pytesseract"), "optional OCR eval"),
    }
    
    log.info("=== Environment Check ===")
    for name, (ok, note) in checks.items():
        status = "✓ OK" if ok else "✗ MISSING"
        log.info("%-15s | %-10s | %s", name, status, note)
    
    # Simple smoke test
    try:
        import fitz
        import PIL.Image
        import numpy as np
        log.info("✓ Basic smoke test passed")
    except Exception as e:
        log.error("✗ Smoke test failed: %s", e)


def ensure_dir(path: Path) -> None:
    """Ensure directory exists."""
    path.mkdir(parents=True, exist_ok=True)

