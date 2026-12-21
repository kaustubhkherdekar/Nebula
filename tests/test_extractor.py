"""Unit tests for rule-based receipt field extraction."""

from __future__ import annotations

from src.extractor import extract_receipt_fields


def test_extract_full_inr_receipt() -> None:
    sample = """
    FRESH BAZAAR
    10 Lake Road, Bengaluru
    Tel: +91 80 5550 9999
    ------------------------------
    Bill No: FB-1024
    Date: 15/11/2026   Time: 14:30
    ------------------------------
    ITEM             QTY   RATE   AMOUNT
    Tomatoes         1.5   40.00   60.00
    Milk 1L          2     55.00  110.00
    ------------------------------
    Subtotal                      Rs. 170.00
    Discount                      Rs. -20.00
    GST (5%)                      Rs.   7.50
    TOTAL                         Rs. 157.50
    Paid via: UPI
    """
    result = extract_receipt_fields(sample)
    assert result.merchant_name == "Fresh Bazaar"
    assert result.store_address == "10 Lake Road, Bengaluru"
    assert result.contact_info == "+91 80 5550 9999"
    assert result.receipt_number == "FB-1024"
    assert result.date == "2026-11-15"
    assert result.time == "14:30"
    assert len(result.items) == 2
    assert result.items[0].quantity == 1.5
    assert result.subtotal == 170.0
    assert result.discount == 20.0
    assert result.tax == 7.5
    assert result.total == 157.5
    assert result.payment_method == "UPI"
    assert result.currency == "INR"


def test_extract_minimal_receipt_preserves_nulls() -> None:
    sample = """
    SMALL SHOP
    Receipt: SS-01
    Date: 2026-12-01
    ITEM     QTY  PRICE  AMT
    Pen       2   1.50   3.00
    TOTAL               $3.00
    """
    result = extract_receipt_fields(sample)
    assert result.merchant_name == "Small Shop"
    assert result.store_address is None
    assert result.contact_info is None
    assert result.time is None
    assert result.discount is None
    assert result.tax is None
    assert result.payment_method is None
    assert result.total == 3.0
    assert result.currency == "USD"


def test_extract_empty_text_invents_nothing() -> None:
    result = extract_receipt_fields("   \n\n  ")
    assert result.merchant_name is None
    assert result.items == []
    assert result.total is None
    assert result.currency is None
