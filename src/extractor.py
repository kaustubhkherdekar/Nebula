"""Rule-based field extraction from raw OCR text into ReceiptData."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Optional

from src.schema import ReceiptData, ReceiptItem

SEPARATOR_RE = re.compile(r"^[\-=*_~—–\s]{4,}$")
HEADER_WORDS_RE = re.compile(
    r"\b(ITEM|ITEMS|DESCRIPTION|DESCRIPTIONS|DESC|CODE/DESC)\b.*"
    r"\b(QTY|QUANTITY|PRICE|S/PRICE|RATE|UNIT|AMT|AMOUNT|TOTAL)\b",
    re.IGNORECASE,
)

HEADER_STOP_RE = re.compile(
    r"\b(?:tax\s+invoice|simplified\s+tax\s+invoice|cash\s+bill|tax\s+cash\s+sales|"
    r"gst\s*(?:id|no|reg)|invoice\s*no|doc(?:ument)?\s*no|sales\s*no|bill\s*no|"
    r"receipt\s*(?:no|#)|terminal\s*:|cashier\s*:)\b",
    re.IGNORECASE,
)

RECEIPT_NO_RE = re.compile(
    r"(?:receipt|bill|invoice|inv|doc(?:ument)?|txn|trans(?:action)?)\s*"
    r"(?:no\.?|number|#)?\s*[:#\-]\s*([A-Z0-9][A-Z0-9\-/]{2,})",
    re.IGNORECASE,
)

ISO_DATE_RE = re.compile(r"\b(\d{4})[-/](\d{2})[-/](\d{2})\b")
DMY_4_DATE_RE = re.compile(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})\b")
DMY_2_DATE_RE = re.compile(r"\b(\d{2})[-/.](\d{2})[-/.](\d{2})\b")
TEXT_DATE_RE = re.compile(
    r"\b(\d{1,2})[\s\-]+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*[,\s\-]+(\d{2,4})\b",
    re.IGNORECASE,
)
TIME_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?\b")

CONTACT_RE = re.compile(
    r"(?:(?:tel|phone|ph|fax|call|email|e-mail|web|website)\s*[:\-]?\s*)?("
    r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"
    r"|\+?\d[\d\s\-()]{7,}\d"
    r"|https?://\S+"
    r"|www\.\S+"
    r")",
    re.IGNORECASE,
)

CONTACT_LABEL_RE = re.compile(
    r"^(?:tel|phone|ph|fax|call|mob|mobile|email|e-mail|web|website)\s*[:\-]?\s*(.+)$",
    re.IGNORECASE,
)

REG_NO_LINE_RE = re.compile(
    r"^(?:\(?\s*(?:co\.?\s*reg|company\s*no|reg\.?\s*no|roc)\s*[:.\-]?\s*)?"
    r"\(?\s*[A-Z0-9]{5,10}[-~][A-Z0-9]\s*\)?$",
    re.IGNORECASE,
)

TRAILING_REG_NO_RE = re.compile(
    r"\s*[\(\[{']?\s*(?:[0-9A-Z?%]{4,9}[-~?][A-Z0-9?%])\s*[\)\]}'|]*\s*$",
    re.IGNORECASE,
)

COMPANY_HINT_RE = re.compile(
    r"\b(?:sdn\.?\s*bhd\.?|s/b|5/b|\$/8|\$/b|bhd\.?|syarikat|enterprise|restaurant|"
    r"bakery|confectionery|deco|mart|store|cafe|bazaar|shop|trading|holdings|"
    r"international|advertising|ltd\.?|llc|inc\.?|pvt\.?|co\.?)\b",
    re.IGNORECASE,
)

ADDRESS_START_RE = re.compile(
    r"^(?:no\.?\s*\d|lot\b|unit\b|jalan\b|jln\b|taman\b|kawasan\b|\d{1,4}\s*,)",
    re.IGNORECASE,
)

# Supports normal decimals ("12.30"), OCR comma decimals ("48,95"), and OCR space after dot ("100. 60").
AMOUNT_TOKEN_RE = re.compile(
    r"([+\-−]?)\s*(?:Rs\.?|INR|RM|MYR|\$|USD|EUR|GBP)?\s*"
    r"(\d+(?:[.,]\s*\d{2}|\.\d{1,2})?)"
)

SUBTOTAL_RE = re.compile(r"\bsub\s*[- ]?\s*total\b", re.IGNORECASE)
DISCOUNT_RE = re.compile(r"\b(?:discount|disc\.?)\b", re.IGNORECASE)
TAX_RE = re.compile(r"\b(?:gst|vat|cgst|sgst|tax)\b", re.IGNORECASE)
SUMMARY_SECTION_RE = re.compile(r"\b(?:gst|tax)\s+summary\b", re.IGNORECASE)

NON_MONETARY_TOTAL_RE = re.compile(
    r"\b(?:total\s+(?:qty|quantity|item|items|unit|units|pcs|pieces|discount|gst|tax)|"
    r"qty\s+tender)\b",
    re.IGNORECASE,
)

ROUNDED_TOTAL_RE = re.compile(
    r"\b(?:round(?:ed|\.\s*d)?\s+total|total\s+rounded|(?:total|jutal|lotal|tutal)\s+after\s+rounding|"
    r"rounding\s+rm)\b",
    re.IGNORECASE,
)

FINAL_TOTAL_RE = re.compile(
    r"\b(?:grand\s+total|net\s+total|total\s+payable|total\s+amt\.?\s+payable|"
    r"amount\s+due|total\s+due|total\s+amount|"
    r"(?:total|lotal|tutal)\s+(?:sales|amt\.?)\s*\(?\s*(?:inclusive|incl\.?))\b",
    re.IGNORECASE,
)

GENERIC_TOTAL_RE = re.compile(r"\b(?:total|totai)\b", re.IGNORECASE)
EXCL_GST_RE = re.compile(r"\b(?:excluding|excl\.?)\s+gst\b", re.IGNORECASE)

PAYMENT_RE = re.compile(
    r"(?:payment\s*(?:method|mode)?|paid\s*(?:via|by)?|tender(?:ed)?)\s*[:\-]\s*([A-Za-z][A-Za-z\s]{1,20})",
    re.IGNORECASE,
)

ITEM_LINE_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9\s&'.,/\-()]+?)\s+"
    r"(?P<qty>\d+(?:\.\d+)?)\s+"
    r"(?:Rs\.?|RM|\$)?\s*(?P<unit>\d+\.\d{1,2}|\d+)\s+"
    r"(?:Rs\.?|RM|\$)?\s*(?P<amount>\d+\.\d{1,2}|\d+)\s*$",
    re.IGNORECASE,
)

ADDRESS_HINT_RE = re.compile(
    r"\b(?:no\.?\s*\d|lot\b|unit\b|jalan|jln\b|taman|tmn\b|road|rd\.?\b|street|st\.?\b|"
    r"lane|ln\.?\b|ave|avenue|blvd|sector|block|marg|nagar|plaza|mall|megamall|floor|"
    r"ground\s+floor|kawasan|perindustrian|batu\s+\d|mukim|city|selangor|johor|klang|"
    r"kuala\s+lumpur|kuching|sarawak|petaling|seri\s+kembangan|setapak|damansara|"
    r"malaysia|\d{5,6})\b|,",
    re.IGNORECASE,
)


def _clean_lines(raw_text: str) -> list[str]:
    """Strip whitespace and remove blank lines while preserving reading order."""
    return [line.strip() for line in raw_text.splitlines() if line.strip()]


def _is_meaningful_text(line: str) -> bool:
    """Filter out short OCR noise lines made of punctuation or stray letters."""
    letters = re.findall(r"[A-Za-z]", line)
    if len(letters) < 3:
        return False
    alnum = re.findall(r"[A-Za-z0-9]", line)
    return (len(alnum) / max(len(line.replace(" ", "")), 1)) >= 0.5


def _parse_amount(line: str) -> Optional[float]:
    """Extract the last monetary value on a summary line."""
    # Remove percentage expressions like "(5%)" or "6%" so we don't accidentally match tax rates.
    cleaned = re.sub(r"\(?\s*\d+(?:\.\d+)?\s*%\s*\)?", "", line)
    matches = list(AMOUNT_TOKEN_RE.finditer(cleaned))
    if not matches:
        return None
    raw_num = matches[-1].group(2)
    # Normalize "48, 95" or "100. 60" or "42,35" into "48.95" / "100.60" / "42.35".
    raw_num = re.sub(r"\s+", "", raw_num)
    if "," in raw_num and "." not in raw_num:
        if re.search(r",\d{2}$", raw_num):
            raw_num = raw_num.replace(",", ".")
        else:
            raw_num = raw_num.replace(",", "")
    else:
        raw_num = raw_num.replace(",", "")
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

    dmy4_match = DMY_4_DATE_RE.search(text)
    if dmy4_match:
        d, m, y = dmy4_match.group(1), dmy4_match.group(2), dmy4_match.group(3)
        for fmt in ("%d-%m-%Y", "%m-%d-%Y"):
            try:
                parsed = datetime.strptime(f"{d}-{m}-{y}", fmt)
                if 1990 <= parsed.year <= 2100:
                    return parsed.strftime("%Y-%m-%d")
            except ValueError:
                continue

    text_match = TEXT_DATE_RE.search(text)
    if text_match:
        day = text_match.group(1)
        mon = text_match.group(2)[:3].title()
        yr = text_match.group(3)
        if len(yr) == 2:
            yr = f"20{yr}"
        try:
            parsed = datetime.strptime(f"{day} {mon} {yr}", "%d %b %Y")
            return parsed.strftime("%Y-%m-%d")
        except ValueError:
            pass

    dmy2_match = DMY_2_DATE_RE.search(text)
    if dmy2_match:
        d, m, y = dmy2_match.group(1), dmy2_match.group(2), dmy2_match.group(3)
        for fmt in ("%d-%m-%y", "%m-%d-%y"):
            try:
                parsed = datetime.strptime(f"{d}-{m}-{y}", fmt)
                if 2000 <= parsed.year <= 2099:
                    return parsed.strftime("%Y-%m-%d")
            except ValueError:
                continue

    return None


def _detect_currency(raw_text: str) -> Optional[str]:
    """Infer currency code from clear printed symbols or codes."""
    if re.search(r"\b(?:RM|MYR)\b", raw_text):
        return "MYR"
    if re.search(r"\b(?:Rs\.?|INR)\b|₹", raw_text, re.IGNORECASE):
        return "INR"
    if re.search(r"\bUSD\b|\$\s*\d", raw_text):
        return "USD"
    if re.search(r"\bEUR\b|€\s*\d", raw_text):
        return "EUR"
    if re.search(r"\bGBP\b|£\s*\d", raw_text):
        return "GBP"
    return None


def _clean_merchant_name(line: str) -> str:
    """Trim registration suffixes and stray edge punctuation from a merchant line."""
    cleaned = line.strip(" .,:;|~-*•")
    cleaned = TRAILING_REG_NO_RE.sub("", cleaned).strip(" .,:;|~-*•")
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    if cleaned.isupper() and not re.search(r"[/&.]", cleaned):
        return cleaned.title()
    return cleaned


def _extract_header_fields(
    lines: list[str],
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Extract merchant_name, store_address, and contact_info from top lines."""
    header_lines: list[str] = []
    for line in lines[:16]:
        if SEPARATOR_RE.match(line):
            break
        if HEADER_WORDS_RE.search(line):
            break
        if HEADER_STOP_RE.search(line):
            break
        if RECEIPT_NO_RE.search(line) or _normalize_date(line) is not None:
            break
        header_lines.append(line)

    contact_info: Optional[str] = None
    non_contact_lines: list[str] = []

    for line in header_lines:
        label_match = CONTACT_LABEL_RE.match(line)
        if label_match:
            if contact_info is None:
                contact_info = label_match.group(1).strip()
            continue

        contact_match = CONTACT_RE.search(line)
        if contact_match and (
            "@" in contact_match.group(1)
            or "www." in contact_match.group(1).lower()
            or "http" in contact_match.group(1).lower()
            or len(re.sub(r"\D", "", contact_match.group(1))) >= 8
        ):
            if contact_info is None:
                contact_info = contact_match.group(1).strip()
            continue

        non_contact_lines.append(line)

    # Pick merchant name: prefer first meaningful line with a company indicator
    # (unless it starts like a street address), otherwise the first clean
    # non-address line with letters (preferring lines not starting with stray digits
    # and not all-lowercase stamps).
    merchant_idx: Optional[int] = None
    for idx, line in enumerate(non_contact_lines):
        stripped = line.strip(" .,:;|~-*")
        if not _is_meaningful_text(stripped) or REG_NO_LINE_RE.match(stripped):
            continue
        if stripped.startswith("(") and stripped.endswith(")"):
            continue
        if COMPANY_HINT_RE.search(stripped) and not ADDRESS_START_RE.match(stripped):
            merchant_idx = idx
            break

    if merchant_idx is None:
        for idx, line in enumerate(non_contact_lines):
            stripped = line.strip(" .,:;|~-*")
            if not _is_meaningful_text(stripped) or REG_NO_LINE_RE.match(stripped):
                continue
            if ADDRESS_HINT_RE.search(stripped):
                continue
            if not stripped.islower() and not re.match(r"^\d", stripped):
                merchant_idx = idx
                break

    if merchant_idx is None:
        for idx, line in enumerate(non_contact_lines):
            stripped = line.strip(" .,:;|~-*")
            if _is_meaningful_text(stripped) and not REG_NO_LINE_RE.match(stripped):
                merchant_idx = idx
                break

    merchant_name: Optional[str] = None
    address_lines: list[str] = []

    if merchant_idx is not None:
        merchant_name = _clean_merchant_name(non_contact_lines[merchant_idx])
        candidate_addr = non_contact_lines[merchant_idx + 1 :]
    else:
        candidate_addr = non_contact_lines

    collecting_address = False
    for line in candidate_addr:
        if not _is_meaningful_text(line) or REG_NO_LINE_RE.match(line):
            continue
        if re.match(r"^(?:co\.?\s*reg|company\s*no|gst\b)", line, re.IGNORECASE):
            continue
        # Skip short secondary brand/shop lines before the address starts.
        if not collecting_address:
            if ADDRESS_HINT_RE.search(line):
                collecting_address = True
                address_lines.append(line.strip(" |"))
        else:
            if len(address_lines) >= 5:
                break
            address_lines.append(line.strip(" |"))

    store_address: Optional[str] = None
    if address_lines:
        joined = " ".join(address_lines)
        joined = re.sub(r"\s*,\s*", ", ", joined)
        store_address = re.sub(r"\s{2,}", " ", joined).strip()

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
            SUMMARY_SECTION_RE.search(line)
            or SUBTOTAL_RE.search(line)
            or DISCOUNT_RE.search(line)
            or ROUNDED_TOTAL_RE.search(line)
            or FINAL_TOTAL_RE.search(line)
            or (GENERIC_TOTAL_RE.search(line) and not NON_MONETARY_TOTAL_RE.search(line))
        ):
            if in_items_section or items:
                break
            continue

        if not in_items_section and saw_header is False:
            if (
                RECEIPT_NO_RE.search(line)
                or _normalize_date(line) is not None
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
            if name and not (
                SUBTOTAL_RE.search(name)
                or DISCOUNT_RE.search(name)
                or TAX_RE.search(name)
                or GENERIC_TOTAL_RE.search(name)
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
    total_priority = 0
    payment_method: Optional[str] = None
    in_summary_section = False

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

        if SUMMARY_SECTION_RE.search(line):
            in_summary_section = True
            continue

        if in_summary_section:
            # Don't let GST/Tax summary tables overwrite the main payable total.
            continue

        if payment_method is None:
            pm_match = PAYMENT_RE.search(line)
            if pm_match:
                payment_method = pm_match.group(1).strip().rstrip(".")

        if SUBTOTAL_RE.search(line):
            val = _parse_amount(line)
            if val is not None:
                subtotal = val
            continue

        if DISCOUNT_RE.search(line) and not GENERIC_TOTAL_RE.search(line):
            val = _parse_amount(line)
            if val is not None:
                discount = abs(val)
            continue

        if NON_MONETARY_TOTAL_RE.search(line):
            # Ignore lines like "Total Qty: 3" or "Total GST: 0.12" for the payable total.
            if TAX_RE.search(line):
                val = _parse_amount(line)
                if val is not None:
                    tax = abs(val)
            continue

        if ROUNDED_TOTAL_RE.search(line):
            val = _parse_amount(line)
            if val is not None and total_priority <= 4:
                total = val
                total_priority = 4
            continue

        if FINAL_TOTAL_RE.search(line):
            val = _parse_amount(line)
            if val is not None and total_priority <= 3:
                total = val
                total_priority = 3
            continue

        if GENERIC_TOTAL_RE.search(line) and not HEADER_WORDS_RE.search(line):
            val = _parse_amount(line)
            if val is not None:
                prio = 1 if EXCL_GST_RE.search(line) else 2
                if prio >= total_priority:
                    total = val
                    total_priority = prio
            continue

        if TAX_RE.search(line) and not re.search(r"\b(?:id|no|reg|invoice)\b", line, re.IGNORECASE):
            val = _parse_amount(line)
            if val is not None:
                tax = abs(val)
            continue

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
