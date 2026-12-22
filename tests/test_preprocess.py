"""Tests for OpenCV receipt preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.preprocess import binarize_image, preprocess_receipt

IMAGES_DIR = Path(__file__).resolve().parent.parent / "nebula_dataset" / "images"


def test_preprocess_returns_grayscale_and_does_not_modify_original() -> None:
    img_path = IMAGES_DIR / "receipt_01.jpg"
    original_bytes = img_path.read_bytes()

    cleaned, angle = preprocess_receipt(img_path)

    assert cleaned.ndim == 2
    assert cleaned.dtype == np.uint8
    assert abs(angle) < 1.0
    assert img_path.read_bytes() == original_bytes

    binary = binarize_image(cleaned)
    assert set(np.unique(binary)).issubset({0, 255})


def test_preprocess_deskews_tilted_receipt() -> None:
    _, angle_16 = preprocess_receipt(IMAGES_DIR / "receipt_16.jpg")

    # receipt_16.jpg is noticeably tilted (~-8 deg).
    assert abs(angle_16) >= 4.0
