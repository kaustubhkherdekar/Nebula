"""Tests verifying nebula_dataset JSONs and Pydantic models against receipt_schema.json."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.evaluate import normalize_expected_record
from src.schema import ReceiptData, load_json_schema

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_DIR = REPO_ROOT / "nebula_dataset" / "expected_json"
IMAGES_DIR = REPO_ROOT / "nebula_dataset" / "images"


def test_expected_dataset_normalizes_to_schema_and_has_images() -> None:
    schema = load_json_schema()
    assert "merchant_name" in schema["required"]
    assert "total" in schema["required"]

    expected_files = sorted(EXPECTED_DIR.glob("*.json"))
    assert len(expected_files) == 20

    for exp_path in expected_files:
        raw = json.loads(exp_path.read_text(encoding="utf-8"))
        normalized, eval_fields, category, _ = normalize_expected_record(raw)
        assert category in {"clean", "difficult", "modified"}
        assert eval_fields == ["merchant_name", "store_address", "date", "total"]

        parsed = ReceiptData.model_validate(normalized)
        assert parsed.merchant_name is not None
        assert parsed.date is not None
        assert parsed.total is not None

        matching_images = [
            IMAGES_DIR / f"{exp_path.stem}{ext}" for ext in (".png", ".jpg", ".jpeg")
        ]
        assert any(p.exists() for p in matching_images), f"No image found for {exp_path.stem}"


def test_schema_rejects_extra_fields_and_bad_date() -> None:
    with pytest.raises(ValidationError):
        ReceiptData(date="18-11-2026")

    with pytest.raises(ValidationError):
        ReceiptData.model_validate({"merchant_name": "Test", "unexpected_field": 123})

    with pytest.raises(ValidationError):
        ReceiptData(discount=-5.0)
