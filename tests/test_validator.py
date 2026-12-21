"""Unit tests for receipt arithmetic consistency and review flagging."""

from __future__ import annotations

from src.schema import ReceiptData, ReceiptItem
from src.validator import validate_receipt_consistency


def _valid_receipt() -> ReceiptData:
    return ReceiptData(
        merchant_name="Test Cafe",
        items=[
            ReceiptItem(name="Tea", quantity=2, unit_price=20.0, amount=40.0),
            ReceiptItem(name="Bun", quantity=1, unit_price=15.0, amount=15.0),
        ],
        subtotal=55.0,
        discount=5.0,
        tax=2.5,
        total=52.5,
        currency="INR",
    )


def test_valid_receipt_passes_consistency() -> None:
    res = validate_receipt_consistency(_valid_receipt())
    assert res.is_consistent is True
    assert res.needs_review is False
    assert res.issues == []


def test_flags_total_mismatch() -> None:
    r = _valid_receipt()
    r.total = 52.58
    res = validate_receipt_consistency(r)
    assert res.needs_review is True
    assert any("total mismatch" in issue for issue in res.issues)


def test_flags_item_math_and_subtotal_mismatch() -> None:
    r = _valid_receipt()
    r.items[0].unit_price = 28.0  # 2 * 28 != 40
    r.subtotal = 60.0  # 40 + 15 != 60
    res = validate_receipt_consistency(r)
    assert res.needs_review is True
    assert any("item #1" in issue for issue in res.issues)
    assert any("subtotal mismatch" in issue for issue in res.issues)


def test_flags_missing_required_core_values() -> None:
    r = ReceiptData()
    res = validate_receipt_consistency(r)
    assert res.needs_review is True
    assert "missing merchant_name" in res.issues
    assert "missing total" in res.issues
    assert "no line items extracted" in res.issues
