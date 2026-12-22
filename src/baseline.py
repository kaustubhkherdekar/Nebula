"""Task 3: Baseline OCR and field extraction pipeline (no preprocessing)."""

from __future__ import annotations

import json
from pathlib import Path

from src.extractor import extract_receipt_fields
from src.ocr import run_baseline_ocr

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMAGES_DIR = REPO_ROOT / "nebula_dataset" / "images"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "baseline"
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def process_baseline(
    images_dir: Path = DEFAULT_IMAGES_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> list[tuple[str, Path, Path]]:
    """Run raw Tesseract OCR + field extraction on every image in images_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not image_paths:
        print(f"No receipt images found in {images_dir}")
        return []

    results: list[tuple[str, Path, Path]] = []
    for image_path in image_paths:
        receipt_id = image_path.stem
        raw_text = run_baseline_ocr(image_path)
        extracted = extract_receipt_fields(raw_text)

        raw_path = output_dir / f"{receipt_id}_raw.txt"
        json_path = output_dir / f"{receipt_id}.json"

        raw_path.write_text(raw_text, encoding="utf-8")
        json_path.write_text(
            json.dumps(extracted.model_dump(), indent=2) + "\n",
            encoding="utf-8",
        )

        print(
            f"[baseline] {image_path.name} -> "
            f"merchant={extracted.merchant_name!r}, "
            f"items={len(extracted.items)}, "
            f"total={extracted.total}, "
            f"currency={extracted.currency}"
        )
        results.append((receipt_id, raw_path, json_path))

    return results


def main() -> None:
    process_baseline()


if __name__ == "__main__":
    main()
