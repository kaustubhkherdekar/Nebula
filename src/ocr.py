"""OCR helpers wrapping Tesseract via pytesseract."""

from __future__ import annotations

from pathlib import Path

import pytesseract
from PIL import Image


def extract_text_from_image(image: Image.Image, config: str = "") -> str:
    """Run Tesseract OCR on a Pillow image."""
    try:
        return pytesseract.image_to_string(image, config=config)
    except pytesseract.TesseractNotFoundError as exc:
        raise RuntimeError(
            "Tesseract OCR executable not found. Install it and ensure "
            "tesseract.exe is on your PATH."
        ) from exc


def run_baseline_ocr(image_path: Path) -> str:
    """Load an image as-is (no preprocessing) and run Tesseract OCR."""
    with Image.open(image_path) as image:
        return extract_text_from_image(image)
