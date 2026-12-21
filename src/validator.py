"""Arithmetic consistency checks and human-review flagging for ReceiptData."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.schema import ReceiptData

TOLERANCE = 0.02


@dataclass
class ValidationResult:
    """Consistency check result for a single extracted receipt."""

    is_consistent: bool
    needs_review: bool
    issues: list[str] = field(default_factory=list)


def validate_receipt_consistency(receipt: ReceiptData, tolerance: float = TOLERANCE) -> ValidationResult:
    """Check internal math and completeness without needing ground truth.

    Flags receipts for human review when totals don't reconcile, line items
    don't match qty * unit_price, or key required values (total/items) are missing.
    """
    issues: list[str] = []

    if receipt.merchant_name is None:
        issues.append("missing merchant_name")
    if receipt.total is None:
        issues.append("missing total")
    if not receipt.items:
        issues.append("no line items extracted")

    # 1. Check each line item: quantity * unit_price == amount
    for idx, item in enumerate(receipt.items, start=1):
        if None not in (item.quantity, item.unit_price, item.amount):
            expected_amt = round(item.quantity * item.unit_price, 2)
            if abs(expected_amt - item.amount) > tolerance:
                issues.append(
                    f"item #{idx} ({item.name!r}) math mismatch: "
                    f"{item.quantity} * {item.unit_price} = {expected_amt}, got {item.amount}"
                )

    # 2. Check sum(item.amount) == subtotal
    item_amounts = [item.amount for item in receipt.items if item.amount is not None]
    if receipt.subtotal is not None and item_amounts and len(item_amounts) == len(receipt.items):
        items_sum = round(sum(item_amounts), 2)
        if abs(items_sum - receipt.subtotal) > tolerance:
            issues.append(
                f"subtotal mismatch: sum of items = {items_sum}, got subtotal = {receipt.subtotal}"
            )

    # 3. Check subtotal - discount + tax == total
    if receipt.subtotal is not None and receipt.total is not None:
        discount = receipt.discount or 0.0
        tax = receipt.tax or 0.0
        expected_total = round(receipt.subtotal - discount + tax, 2)
        if abs(expected_total - receipt.total) > tolerance:
            issues.append(
                f"total mismatch: {receipt.subtotal} - {discount} + {tax} = {expected_total}, "
                f"got total = {receipt.total}"
            )

    is_consistent = not issues
    return ValidationResult(
        is_consistent=is_consistent,
        needs_review=not is_consistent,
        issues=issues,
    )
