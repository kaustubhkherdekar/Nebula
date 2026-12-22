"""Task 4: Preprocessed OCR and field extraction pipeline (OpenCV + Tesseract)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
from PIL import Image

from src.extractor import extract_receipt_fields
from src.ocr import extract_text_from_image
from src.preprocess import preprocess_receipt

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMAGES_DIR = REPO_ROOT / "nebula_dataset" / "images"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "preprocessed"
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg"}

# --oem 3: default LSTM engine; --psm 6: assume a single uniform block of text.
RECEIPT_OCR_CONFIG = "--oem 3 --psm 6"


def process_preprocessed(
    images_dir: Path = DEFAULT_IMAGES_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> list[tuple[str, Path, Path, Path]]:
    """Preprocess each receipt image, run OCR, extract fields, and save outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not image_paths:
        print(f"No receipt images found in {images_dir}")
        return []

    results: list[tuple[str, Path, Path, Path]] = []
    for image_path in image_paths:
        receipt_id = image_path.stem
        cleaned_img, skew_angle = preprocess_receipt(image_path)

        img_out_path = output_dir / f"{receipt_id}_preprocessed.png"
        cv2.imwrite(str(img_out_path), cleaned_img)

        pil_cleaned = Image.fromarray(cleaned_img)
        raw_text = extract_text_from_image(pil_cleaned, config=RECEIPT_OCR_CONFIG)
        extracted = extract_receipt_fields(raw_text)

        raw_path = output_dir / f"{receipt_id}_raw.txt"
        json_path = output_dir / f"{receipt_id}.json"

        raw_path.write_text(raw_text, encoding="utf-8")
        json_path.write_text(
            json.dumps(extracted.model_dump(), indent=2) + "\n",
            encoding="utf-8",
        )

        print(
            f"[preprocessed] {image_path.name} (deskew={skew_angle:+.2f} deg) -> "
            f"merchant={extracted.merchant_name!r}, "
            f"items={len(extracted.items)}, "
            f"total={extracted.total}, "
            f"currency={extracted.currency}"
        )
        results.append((receipt_id, img_out_path, raw_path, json_path))

    return results


def main() -> None:
    process_preprocessed()


if __name__ == "__main__":
    main()
