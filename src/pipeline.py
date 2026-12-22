"""Task 6: Integrated end-to-end NEBULA receipt processing pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from PIL import Image

from src.baseline import DEFAULT_IMAGES_DIR, DEFAULT_OUTPUT_DIR as DEFAULT_BASELINE_DIR, process_baseline
from src.evaluate import (
    DEFAULT_EXPECTED_DIR,
    DEFAULT_REPORT_PATH,
    evaluate_all,
    print_report,
)
from src.extractor import extract_receipt_fields
from src.ocr import extract_text_from_image
from src.preprocess import preprocess_receipt
from src.preprocessed_pipeline import (
    DEFAULT_OUTPUT_DIR as DEFAULT_PREPROCESSED_DIR,
    RECEIPT_OCR_CONFIG,
    process_preprocessed,
)
from src.validator import validate_receipt_consistency


def process_single_receipt(
    image_path: Path,
    output_dir: Path = DEFAULT_PREPROCESSED_DIR,
) -> dict:
    """Run preprocess -> OCR -> extract -> validate on a single receipt image."""
    if not image_path.exists():
        raise FileNotFoundError(f"Receipt image not found: {image_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    receipt_id = image_path.stem

    cleaned_img, skew_angle = preprocess_receipt(image_path)
    img_out_path = output_dir / f"{receipt_id}_preprocessed.png"
    cv2.imwrite(str(img_out_path), cleaned_img)

    raw_text = extract_text_from_image(Image.fromarray(cleaned_img), config=RECEIPT_OCR_CONFIG)
    extracted = extract_receipt_fields(raw_text)
    validation = validate_receipt_consistency(extracted)

    raw_path = output_dir / f"{receipt_id}_raw.txt"
    json_path = output_dir / f"{receipt_id}.json"
    raw_path.write_text(raw_text, encoding="utf-8")
    json_path.write_text(json.dumps(extracted.model_dump(), indent=2) + "\n", encoding="utf-8")

    status = "REVIEW" if validation.needs_review else "OK"
    print(f"[{status}] {image_path.name} (deskew={skew_angle:+.2f} deg)")
    print(f"  merchant : {extracted.merchant_name}")
    print(f"  date     : {extracted.date}  time: {extracted.time}")
    print(f"  items    : {len(extracted.items)}")
    print(f"  total    : {extracted.total} {extracted.currency or ''}".rstrip())
    if validation.issues:
        print("  issues   :")
        for issue in validation.issues:
            print(f"    - {issue}")
    print(f"  saved    : {json_path}")

    return {
        "receipt_id": receipt_id,
        "skew_angle": skew_angle,
        "data": extracted.model_dump(),
        "is_consistent": validation.is_consistent,
        "needs_review": validation.needs_review,
        "issues": validation.issues,
        "output_json": str(json_path),
    }


def run_full_pipeline(
    images_dir: Path = DEFAULT_IMAGES_DIR,
    expected_dir: Path = DEFAULT_EXPECTED_DIR,
    baseline_dir: Path = DEFAULT_BASELINE_DIR,
    preprocessed_dir: Path = DEFAULT_PREPROCESSED_DIR,
    report_path: Path = DEFAULT_REPORT_PATH,
    *,
    skip_baseline: bool = False,
    skip_eval: bool = False,
) -> dict | None:
    """Execute baseline OCR, preprocessed OCR, and evaluation in sequence."""
    if not skip_baseline:
        print("=== Step 1: Baseline OCR (no preprocessing) ===")
        process_baseline(images_dir=images_dir, output_dir=baseline_dir)
        print()

    print("=== Step 2: Preprocessed OCR (OpenCV + Tesseract) ===")
    process_preprocessed(images_dir=images_dir, output_dir=preprocessed_dir)
    print()

    if not skip_eval and expected_dir.exists() and any(expected_dir.glob("*.json")):
        print("=== Step 3: Evaluation & Consistency Check ===")
        report = evaluate_all(
            expected_dir=expected_dir,
            baseline_dir=baseline_dir,
            preprocessed_dir=preprocessed_dir,
            report_path=report_path,
        )
        print_report(report)
        print(f"\nSaved JSON report to {report_path}")
        return report

    print("=== Step 3: Validation Summary (no expected JSONs evaluated) ===")
    for json_path in sorted(preprocessed_dir.glob("*.json")):
        data = json.loads(json_path.read_text(encoding="utf-8"))
        from src.schema import ReceiptData

        result = validate_receipt_consistency(ReceiptData.model_validate(data))
        status = "REVIEW" if result.needs_review else "OK"
        print(f"  {json_path.stem}: {status}")
        for issue in result.issues:
            print(f"    - {issue}")
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the integrated NEBULA receipt processing & verification pipeline."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Process a single receipt image instead of the full dataset folder.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=DEFAULT_IMAGES_DIR,
        help="Directory containing input receipt images.",
    )
    parser.add_argument(
        "--expected-dir",
        type=Path,
        default=DEFAULT_EXPECTED_DIR,
        help="Directory containing ground-truth expected JSON files.",
    )
    parser.add_argument(
        "--skip-baseline",
        action="store_true",
        help="Skip running the naive baseline OCR step.",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip comparison against nebula_dataset/expected_json/ JSONs.",
    )
    args = parser.parse_args()

    if args.image is not None:
        process_single_receipt(args.image)
    else:
        run_full_pipeline(
            images_dir=args.images_dir,
            expected_dir=args.expected_dir,
            skip_baseline=args.skip_baseline,
            skip_eval=args.skip_eval,
        )


if __name__ == "__main__":
    main()
