"""Unit and integration tests for evaluation scoring."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.evaluate import normalize_expected_record, score_receipt
from src.ocr import resolve_tesseract_cmd
from src.pipeline import run_full_pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_score_receipt_handles_missing_prediction() -> None:
    expected = {
        "merchant_name": "Demo",
        "store_address": None,
        "contact_info": None,
        "receipt_number": "D-1",
        "date": "2026-12-01",
        "time": None,
        "items": [{"name": "Item A", "quantity": 1, "unit_price": 10.0, "amount": 10.0}],
        "subtotal": 10.0,
        "discount": None,
        "tax": None,
        "total": 10.0,
        "payment_method": "Cash",
        "currency": "USD",
    }
    score = score_receipt(None, expected)
    assert score["missing_prediction"] is True
    assert score["needs_review"] is True
    assert score["normalized_matches"] == 0
    assert score["exact_items"] == 0


def test_score_receipt_case_insensitive_vs_strict() -> None:
    base = {
        "merchant_name": "GreenBasket Mart",
        "store_address": None,
        "contact_info": None,
        "receipt_number": "G-1",
        "date": "2026-12-01",
        "time": None,
        "items": [{"name": "Apple", "quantity": 1, "unit_price": 5.0, "amount": 5.0}],
        "subtotal": 5.0,
        "discount": None,
        "tax": None,
        "total": 5.0,
        "payment_method": "UPI",
        "currency": "INR",
    }
    actual = dict(base, merchant_name="Greenbasket Mart")
    score = score_receipt(actual, base)
    assert score["strict_matches"] == 11
    assert score["normalized_matches"] == 12
    assert score["exact_items"] == 1
    assert score["needs_review"] is False


def test_normalize_sroie_expected_record() -> None:
    sroie_raw = {
        "source": "SROIE",
        "category": "modified",
        "entities": {
            "company": "UNIHAKKA INTERNATIONAL SDN BHD",
            "date": "05 MAR 2018",
            "address": "12, JALAN TAMPOI 7/4",
            "total": "$8.20",
        },
    }
    expected, fields, category, has_items = normalize_expected_record(sroie_raw)
    assert category == "modified"
    assert has_items is False
    assert fields == ["merchant_name", "store_address", "date", "total"]
    assert expected["merchant_name"] == "UNIHAKKA INTERNATIONAL SDN BHD"
    assert expected["date"] == "2018-03-05"
    assert expected["total"] == 8.2


@pytest.mark.skipif(resolve_tesseract_cmd() is None, reason="Tesseract OCR not installed")
def test_end_to_end_pipeline_improves_over_baseline(tmp_path: Path) -> None:
    report = run_full_pipeline(
        images_dir=REPO_ROOT / "nebula_dataset" / "images",
        expected_dir=REPO_ROOT / "nebula_dataset" / "expected_json",
        baseline_dir=tmp_path / "baseline",
        preprocessed_dir=tmp_path / "preprocessed",
        report_path=tmp_path / "report.json",
    )
    assert report is not None
    b = report["summary"]["baseline"]
    p = report["summary"]["preprocessed"]
    assert p["receipts"] == 20
    assert p["scalar_normalized_accuracy_pct"] > b["scalar_normalized_accuracy_pct"]
    assert (tmp_path / "report.json").exists()
