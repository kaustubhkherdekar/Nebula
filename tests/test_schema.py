"""Tests verifying dataset JSONs and Pydantic models against receipt_schema.json."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.schema import ReceiptData, load_json_schema
from src.validator import validate_receipt_consistency

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_DIR = REPO_ROOT / "dataset" / "expected"
IMAGES_DIR = REPO_ROOT / "dataset" / "images"


def test_expected_dataset_matches_schema_and_images() -> None:
    schema = load_json_schema()
    required_keys = set(schema["required"])
    item_required_keys = set(schema["properties"]["items"]["items"]["required"])

    expected_files = sorted(EXPECTED_DIR.glob("*.json"))
    assert len(expected_files) >= 5

    for exp_path in expected_files:
        raw = json.loads(exp_path.read_text(encoding="utf-8"))
        assert set(raw.keys()) == required_keys
        for item in raw["items"]:
            assert set(item.keys()) == item_required_keys

        parsed = ReceiptData.model_validate(raw)
        validation = validate_receipt_consistency(parsed)
        assert validation.is_consistent, f"{exp_path.name} failed math check: {validation.issues}"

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
