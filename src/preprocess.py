"""Task 4: OpenCV image preprocessing module for receipt OCR."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR/BGRA image to single-channel grayscale."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def upscale_if_small(gray: np.ndarray, target_width: int = 1400) -> np.ndarray:
    """Upscale low/medium-width receipts with cubic interpolation for sharper OCR."""
    height, width = gray.shape[:2]
    if width >= target_width:
        return gray
    scale = target_width / float(width)
    return cv2.resize(
        gray,
        (int(round(width * scale)), int(round(height * scale))),
        interpolation=cv2.INTER_CUBIC,
    )


def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Flatten uneven shadows and lighting gradients by dividing out the background."""
    # Large Gaussian blur estimates the slow-varying paper brightness / shadow.
    kernel_size = max(51, (min(gray.shape[:2]) // 10) | 1)
    background = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
    normalized = cv2.divide(gray, background, scale=255)
    return normalized


def denoise_image(gray: np.ndarray) -> np.ndarray:
    """Reduce sensor/paper grain while keeping text edges sharp."""
    return cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)


def binarize_image(gray: np.ndarray) -> np.ndarray:
    """Convert illumination-normalized grayscale text into crisp black-on-white."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def _rotate_image(image: np.ndarray, angle: float, border_value: int = 255) -> np.ndarray:
    """Rotate image around its center without clipping corners."""
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def estimate_skew_angle(binary: np.ndarray, max_angle: float = 8.0) -> float:
    """Estimate receipt tilt angle (degrees) via horizontal projection variance.

    Text lines form sharp horizontal peaks/valleys when perfectly level,
    so the variance of row sums is maximized at the true deskew angle.
    """
    # Downsample for fast, robust angle search and invert so text pixels are bright.
    h, w = binary.shape[:2]
    scale = min(1.0, 600.0 / float(max(h, w)))
    small = cv2.resize(
        binary,
        (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    inverted = (255 - small).astype(np.float32)

    def score(angle: float) -> float:
        rotated = _rotate_image(inverted, angle, border_value=0)
        row_sums = np.sum(rotated, axis=1)
        return float(np.var(row_sums))

    # Coarse search: -max_angle to +max_angle in 0.5 degree steps.
    coarse_angles = np.arange(-max_angle, max_angle + 0.01, 0.5)
    best_angle = max(coarse_angles, key=score)

    # Fine search around the best coarse angle in 0.1 degree steps.
    fine_angles = np.arange(best_angle - 0.6, best_angle + 0.61, 0.1)
    best_angle = max(fine_angles, key=score)

    return round(float(best_angle), 2)


def deskew_image(binary: np.ndarray, min_angle_threshold: float = 0.25) -> tuple[np.ndarray, float]:
    """Straighten a tilted binary receipt image; skip tiny negligible angles."""
    angle = estimate_skew_angle(binary)
    if abs(angle) < min_angle_threshold:
        return binary, 0.0
    rotated = _rotate_image(binary, angle, border_value=255)
    # Re-threshold lightly after cubic rotation to keep strokes crisp.
    _, crisp = cv2.threshold(rotated, 180, 255, cv2.THRESH_BINARY)
    return crisp, angle


def remove_horizontal_rules(binary: np.ndarray) -> np.ndarray:
    """Erase horizontal separator lines (----, ====, ____) that confuse OCR line grouping.

    Detects rows made of wide solid rules or dense runs of flat dash-like strokes
    spanning a significant fraction of the receipt width, leaving text, decimals,
    and standalone minus signs/hyphens untouched.
    """
    h, w = binary.shape[:2]
    inv = 255 - binary
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)

    # Track flat dash-like components grouped by vertical center band.
    max_rule_height = max(12, int(h * 0.015))
    band_size = max(10, int(h * 0.012))
    band_widths: dict[int, int] = {}
    band_labels: dict[int, list[int]] = {}
    to_erase: set[int] = set()

    for label in range(1, num_labels):
        _, top, comp_w, comp_h, _ = stats[label]
        if comp_h == 0 or comp_h > max_rule_height:
            continue

        # Single long solid horizontal rule.
        if comp_w >= w * 0.25:
            to_erase.add(label)
            continue

        # Flat dash / equals segment.
        aspect = comp_w / float(comp_h)
        if comp_w >= 8 and aspect >= 1.5:
            band = (top + comp_h // 2) // band_size
            band_widths[band] = band_widths.get(band, 0) + comp_w
            band_labels.setdefault(band, []).append(label)

    # Only erase bands that look like full-width horizontal separators (>= 30% ink width
    # and at least 5 repeated dash segments).
    for band, total_w in band_widths.items():
        members = band_labels[band]
        if len(members) >= 5 and total_w >= w * 0.30:
            to_erase.update(members)

    if not to_erase:
        return binary

    cleaned = binary.copy()
    mask = np.isin(labels, list(to_erase))
    cleaned[mask] = 255
    return cleaned


def add_white_border(image: np.ndarray, padding: int = 24) -> np.ndarray:
    """Pad image with a clean white margin so Tesseract reads edge lines cleanly."""
    return cv2.copyMakeBorder(
        image,
        padding,
        padding,
        padding,
        padding,
        cv2.BORDER_CONSTANT,
        value=255,
    )


def preprocess_receipt(image_path: Path) -> tuple[np.ndarray, float]:
    """Run the full OpenCV cleanup pipeline on a receipt image file.

    Returns (cleaned_binary_image, detected_skew_angle_degrees).
    Never modifies the original image on disk.
    """
    raw = cv2.imread(str(image_path))
    if raw is None:
        raise ValueError(f"Could not read image: {image_path}")

    gray = to_grayscale(raw)
    upscaled = upscale_if_small(gray, target_width=1400)
    even_light = normalize_illumination(upscaled)
    denoised = denoise_image(even_light)
    binary = binarize_image(denoised)
    deskewed, angle = deskew_image(binary)
    no_rules = remove_horizontal_rules(deskewed)
    cleaned = add_white_border(no_rules, padding=24)
    return cleaned, angle
