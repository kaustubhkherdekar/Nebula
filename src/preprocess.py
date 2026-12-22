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


def resize_for_ocr(gray: np.ndarray, min_width: int = 1400, max_width: int = 2000) -> np.ndarray:
    """Normalize receipt width into an OCR-friendly range (upscale small, downscale huge)."""
    height, width = gray.shape[:2]
    if width < min_width:
        scale = min_width / float(width)
        return cv2.resize(
            gray,
            (int(round(width * scale)), int(round(height * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
    if width > max_width:
        scale = max_width / float(width)
        return cv2.resize(
            gray,
            (int(round(width * scale)), int(round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return gray


def upscale_if_small(gray: np.ndarray, target_width: int = 1400) -> np.ndarray:
    """Upscale low/medium-width receipts with cubic interpolation for sharper OCR."""
    return resize_for_ocr(gray, min_width=target_width, max_width=2000)


def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Flatten uneven shadows and lighting gradients by dividing out the background."""
    # Large Gaussian blur estimates the slow-varying paper brightness / shadow.
    kernel_size = max(51, (min(gray.shape[:2]) // 10) | 1)
    background = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
    # Guard against near-zero dark scanner borders causing division artifacts.
    safe_bg = np.maximum(background, 16)
    normalized = cv2.divide(gray, safe_bg, scale=255)
    return normalized


def stretch_interior_contrast(gray: np.ndarray) -> np.ndarray:
    """Boost faint thermal/dot-matrix ink using interior percentiles (ignoring dark borders)."""
    h, w = gray.shape[:2]
    mh, mw = int(h * 0.05), int(w * 0.05)
    interior = gray[mh : h - mh, mw : w - mw] if (h > 40 and w > 40) else gray
    p_low, p_high = np.percentile(interior, (1, 80))
    if p_high <= p_low + 10:
        return gray
    stretched = (gray.astype(np.float32) - float(p_low)) * (255.0 / float(p_high - p_low))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def denoise_image(gray: np.ndarray) -> np.ndarray:
    """Gently reduce paper/sensor grain while preserving thin faint receipt strokes."""
    return cv2.fastNlMeansDenoising(gray, None, h=5, templateWindowSize=7, searchWindowSize=21)


def binarize_image(gray: np.ndarray) -> np.ndarray:
    """Convert grayscale text into black-on-white using local adaptive thresholding."""
    block_size = max(31, (min(gray.shape[:2]) // 35) | 1)
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        12,
    )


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


def estimate_skew_angle(binary: np.ndarray, max_angle: float = 15.0) -> float:
    """Estimate receipt tilt angle (degrees) via horizontal projection variance.

    Text lines form sharp horizontal peaks/valleys when perfectly level,
    so the variance of row sums is maximized at the true deskew angle.
    """
    # Crop outer 5% margin to prevent dark scanner borders from biasing skew estimation.
    h, w = binary.shape[:2]
    mh, mw = int(h * 0.05), int(w * 0.05)
    cropped = binary[mh : h - mh, mw : w - mw] if (h > 40 and w > 40) else binary

    ch, cw = cropped.shape[:2]
    scale = min(1.0, 600.0 / float(max(ch, cw)))
    small = cv2.resize(
        cropped,
        (max(1, int(cw * scale)), max(1, int(ch * scale))),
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


def deskew_image(
    image: np.ndarray,
    *,
    binary_for_angle: np.ndarray | None = None,
    min_angle_threshold: float = 0.25,
) -> tuple[np.ndarray, float]:
    """Straighten a tilted receipt image; skip tiny negligible angles."""
    ref = binary_for_angle if binary_for_angle is not None else image
    angle = estimate_skew_angle(ref)
    if abs(angle) < min_angle_threshold:
        return image, 0.0
    rotated = _rotate_image(image, angle, border_value=255)
    return rotated, angle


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
    """Run the OpenCV cleanup pipeline on a receipt image file.

    Preserves anti-aliased grayscale ink (ideal for Tesseract LSTM) after
    resizing, illumination normalization, interior contrast stretching, and deskewing.
    Returns (cleaned_grayscale_image, detected_skew_angle_degrees).
    Never modifies the original image on disk.
    """
    raw = cv2.imread(str(image_path))
    if raw is None:
        raise ValueError(f"Could not read image: {image_path}")

    gray = to_grayscale(raw)
    resized = resize_for_ocr(gray, min_width=1400, max_width=2000)
    even_light = normalize_illumination(resized)
    contrasted = stretch_interior_contrast(even_light)
    binary_mask = binarize_image(contrasted)
    deskewed, angle = deskew_image(contrasted, binary_for_angle=binary_mask)
    cleaned = add_white_border(deskewed, padding=24)
    return cleaned, angle
