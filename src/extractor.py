"""Rule-based field extraction from raw OCR text into ReceiptData."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Optional

from src.schema import ReceiptData, ReceiptItem

SEPARATOR_RE = re.compile(r"^[\-=*_~—–\s]{4,}$")
HEADER_WORDS_RE = re.compile(
    r"\b(ITEM|ITEMS|DESCRIPTION|DESC)\b.*\b(QTY|QUANTITY|PRICE|RATE|UNIT|AMT|AMOUNT|TOTAL)\b",
    re.IGNORECASE,
)

RECEIPT_NO_RE = re.compile(
    r"(?:receipt|bill|invoice|inv|txn|trans(?:action)?)\s*(?:no\.?|number|#)?\s*[:#\-]?\s*([A-Z0-9][A-Z0-9\-/]{2,})",
    re.IGNORECASE,
)

ISO_DATE_RE = re.compile(r"\b(\d{4})[-/](\d{2})[-/](\d{2})\b")
DMY_DATE_RE = re.compile(r"\b(\d{2})[-/](\d{2})[-/](\d{4})\b")
TIME_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?\b")

CONTACT_RE = re.compile(
    r"(?:(?:tel|phone|ph|call|email|e-mail|web|website)\s*[:\-]?\s*)?("
    r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"
    r"|\+?\d[\d\s\-()]{7,}\d"
    r"|https?://\S+"
    r"|www\.\S+"
    r")",
    re.IGNORECASE,
)

CONTACT_LABEL_RE = re.compile(
    r"^(?:tel|phone|ph|call|mob|mobile|email|e-mail|web|website)\s*[:\-]?\s*(.+)$",
    re.IGNORECASE,
)

AMOUNT_TOKEN_RE = re.compile(r"([+\-−]?)\s*(?:Rs\.?|INR|\$|USD|EUR|GBP)?\s*(\d+(?:[.,]\d{1,2})?)")

SUBTOTAL_RE = re.compile(r"\bsub\s*[- ]?\s*total\b", re.IGNORECASE)
DISCOUNT_RE = re.compile(r"\b(?:discount|disc\.?)\b", re.IGNORECASE)
TAX_RE = re.compile(r"\b(?:gst|vat|cgst|sgst|tax)\b", re.IGNORECASE)
TOTAL_RE = re.compile(
    r"\b(?:grand\s+total|net\s+total|amount\s+due|total\s+due|total)\b",
    re.IGNORECASE,
)
PAYMENT_RE = re.compile(
    r"(?:payment\s*(?:method|mode)?|paid\s*(?:via|by)?|tender(?:ed)?)\s*[:\-]\s*([A-Za-z][A-Za-z\s]{1,20})",
    re.IGNORECASE,
)

ITEM_LINE_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9\s&'.,/\-()]+?)\s+"
    r"(?P<qty>\d+(?:\.\d+)?)\s+"
    r"(?:Rs\.?|\$)?\s*(?P<unit>\d+\.\d{1,2}|\d+)\s+"
    r"(?:Rs\.?|\$)?\s*(?P<amount>\d+\.\d{1,2}|\d+)\s*$",
    re.IGNORECASE,
)

ADDRESS_HINT_RE = re.compile(
    r"\b(road|rd|street|st|lane|ln|ave|avenue|blvd|sector|block|marg|nagar|plaza|mall|floor|city|\d{5,6})\b|,",
    re.IGNORECASE,
)


def _clean_lines(raw_text: str) -> list[str]:
    """Strip whitespace and remove blank lines while preserving reading order."""
    return [line.strip() for line in raw_text.splitlines() if line.strip()]


def _parse_amount(line: str) -> Optional[float]:
    """Extract the last monetary value on a summary line."""
    # Remove percentage expressions like "(5%)" so we don't accidentally match "5".
    cleaned = re.sub(r"\(\s*\d+(?:\.\d+)?\s*%\s*\)", "", line)
    matches = list(AMOUNT_TOKEN_RE.finditer(cleaned))
    if not matches:
        return None
    raw_num = matches[-1].group(2).replace(",", "")
    try:
        return round(float(raw_num), 2)
    except ValueError:
        return None


def _normalize_date(text: str) -> Optional[str]:
    """Find and normalize the first valid date to ISO YYYY-MM-DD."""
    iso_match = ISO_DATE_RE.search(text)
    if iso_match:
        candidate = f"{iso_match.group(1)}-{iso_match.group(2)}-{iso_match.group(3)}"
        try:
            datetime.strptime(candidate, "%Y-%m-%d")
            return candidate
        except ValueError:
            pass

    dmy_match = DMY_DATE_RE.search(text)
    if dmy_match:
        d, m, y = dmy_match.group(1), dmy_match.group(2), dmy_match.group(3)
        for fmt in ("%d-%m-%Y", "%m-%d-%Y"):
            try:
                parsed = datetime.strptime(f"{d}-{m}-{y}", fmt)
                return parsed.strftime("%Y-%m-%d")
            except ValueError:
                continue

    return None


def _detect_currency(raw_text: str) -> Optional[str]:
    """Infer currency code from clear printed symbols or codes."""
    if re.search(r"\b(?:Rs\.?|INR)\b|₹", raw_text, re.IGNORECASE):
        return "INR"
    if re.search(r"\bUSD\b|\$", raw_text):
        return "USD"
    if re.search(r"\bEUR\b|€", raw_text):
        return "EUR"
    if re.search(r"\bGBP\b|£", raw_text):
        return "GBP"
    return None


def _extract_header_fields(
    lines: list[str],
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Extract merchant_name, store_address, and contact_info from top lines."""
    header_lines: list[str] = []
    for line in lines:
        if SEPARATOR_RE.match(line):
            break
        if RECEIPT_NO_RE.search(line) or ISO_DATE_RE.search(line) or DMY_DATE_RE.search(line):
            break
        if HEADER_WORDS_RE.search(line):
            break
        header_lines.append(line)

    merchant_name: Optional[str] = None
    store_address: Optional[str] = None
    contact_info: Optional[str] = None

    for line in header_lines:
        label_match = CONTACT_LABEL_RE.match(line)
        if label_match and contact_info is None:
            contact_info = label_match.group(1).strip()
            continue

        contact_match = CONTACT_RE.search(line)
        if contact_match and contact_info is None and (
            "@" in contact_match.group(1) or len(re.sub(r"\D", "", contact_match.group(1))) >= 8
        ):
            contact_info = contact_match.group(1).strip()
            continue

        if merchant_name is None and re.search(r"[A-Za-z]", line):
            merchant_name = line.title() if line.isupper() else line
            continue

        if store_address is None and ADDRESS_HINT_RE.search(line):
            store_address = line

    return merchant_name, store_address, contact_info


def _extract_items(lines: list[str]) -> list[ReceiptItem]:
    """Extract line items found in the table section of a receipt."""
    items: list[ReceiptItem] = []
    in_items_section = False
    saw_header = False

    for line in lines:
        if HEADER_WORDS_RE.search(line):
            saw_header = True
            in_items_section = True
            continue

        if saw_header and SEPARATOR_RE.match(line):
            if items:
                break
            continue

        if (
            SUBTOTAL_RE.search(line)
            or DISCOUNT_RE.search(line)
            or TAX_RE.search(line)
            or TOTAL_RE.search(line)
        ):
            if in_items_section or items:
                break
            continue

        if not in_items_section and saw_header is False:
            # Skip metadata lines before table header unless line cleanly matches item pattern.
            if (
                RECEIPT_NO_RE.search(line)
                or ISO_DATE_RE.search(line)
                or DMY_DATE_RE.search(line)
                or PAYMENT_RE.search(line)
            ):
                continue

        match = ITEM_LINE_RE.match(line)
        if match:
            try:
                qty = float(match.group("qty"))
                unit_price = float(match.group("unit"))
                amount = float(match.group("amount"))
            except ValueError:
                continue

            name = re.sub(r"\s{2,}", " ", match.group("name").strip())
            # Filter out accidental matches against summary labels.
            if name and not (
                SUBTOTAL_RE.search(name)
                or DISCOUNT_RE.search(name)
                or TAX_RE.search(name)
                or TOTAL_RE.search(name)
            ):
                items.append(
                    ReceiptItem(
                        name=name,
                        quantity=qty,
                        unit_price=unit_price,
                        amount=amount,
                    )
                )
                in_items_section = True

    return items


def extract_receipt_fields(raw_text: str) -> ReceiptData:
    """Parse raw OCR text into a validated ReceiptData object."""
    lines = _clean_lines(raw_text)

    merchant_name, store_address, contact_info = _extract_header_fields(lines)

    receipt_number: Optional[str] = None
    date: Optional[str] = None
    time_value: Optional[str] = None
    subtotal: Optional[float] = None
    discount: Optional[float] = None
    tax: Optional[float] = None
    total: Optional[float] = None
    payment_method: Optional[str] = None

    for line in lines:
        if receipt_number is None:
            rn_match = RECEIPT_NO_RE.search(line)
            if rn_match:
                receipt_number = rn_match.group(1).strip()

        if date is None:
            date = _normalize_date(line)

        if time_value is None:
            t_match = TIME_RE.search(line)
            if t_match:
                time_value = t_match.group(0)

        if SUBTOTAL_RE.search(line):
            val = _parse_amount(line)
            if val is not None:
                subtotal = val
            continue

        if DISCOUNT_RE.search(line):
            val = _parse_amount(line)
            if val is not None:
                discount = abs(val)
            continue

        if TAX_RE.search(line):
            val = _parse_amount(line)
            if val is not None:
                tax = abs(val)
            continue

        if TOTAL_RE.search(line):
            # Avoid matching table column headers such as "ITEM QTY UNIT TOTAL"
            val = _parse_amount(line)
            if val is not None:
                total = val
            continue

        if payment_method is None:
            pm_match = PAYMENT_RE.search(line)
            if pm_match:
                payment_method = pm_match.group(1).strip().rstrip(".")

    items = _extract_items(lines)
    currency = _detect_currency(raw_text)

    return ReceiptData(
        merchant_name=merchant_name,
        store_address=store_address,
        contact_info=contact_info,
        receipt_number=receipt_number,
        date=date,
        time=time_value,
        items=items,
        subtotal=subtotal,
        discount=discount,
        tax=tax,
        total=total,
        payment_method=payment_method,
        currency=currency,
    )
