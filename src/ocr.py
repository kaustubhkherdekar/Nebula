"""OCR helpers wrapping Tesseract via pytesseract."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytesseract
from PIL import Image

_COMMON_WINDOWS_TESSERACT_PATHS = (
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
)


def resolve_tesseract_cmd() -> str | None:
    """Return the path to the tesseract executable, checking PATH and standard locations."""
    found = shutil.which("tesseract")
    if found:
        return found
    for candidate in _COMMON_WINDOWS_TESSERACT_PATHS:
        if candidate.is_file():
            return str(candidate)
    return None


def _configure_tesseract() -> None:
    cmd = resolve_tesseract_cmd()
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd


def extract_text_from_image(image: Image.Image, config: str = "") -> str:
    """Run Tesseract OCR on a Pillow image."""
    _configure_tesseract()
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
