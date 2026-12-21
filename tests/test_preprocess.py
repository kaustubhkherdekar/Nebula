"""Tests for OpenCV receipt preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.preprocess import preprocess_receipt

IMAGES_DIR = Path(__file__).resolve().parent.parent / "dataset" / "images"


def test_preprocess_returns_binary_and_does_not_modify_original() -> None:
    img_path = IMAGES_DIR / "receipt_001.png"
    original_bytes = img_path.read_bytes()

    cleaned, angle = preprocess_receipt(img_path)

    assert cleaned.ndim == 2
    assert cleaned.dtype == np.uint8
    assert set(np.unique(cleaned)).issubset({0, 255})
    assert abs(angle) < 0.5
    assert img_path.read_bytes() == original_bytes


def test_preprocess_deskews_tilted_receipts() -> None:
    _, angle_2 = preprocess_receipt(IMAGES_DIR / "receipt_002.png")
    _, angle_5 = preprocess_receipt(IMAGES_DIR / "receipt_005.png")

    # receipt_002 was tilted +3.8 deg, receipt_005 was tilted -3.2 deg.
    assert -4.5 <= angle_2 <= -3.0
    assert 2.5 <= angle_5 <= 4.0
