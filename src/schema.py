"""Pydantic models matching schemas/receipt_schema.json."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schemas" / "receipt_schema.json"
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ReceiptItem(BaseModel):
    """A single line item extracted from a receipt."""

    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = None
    quantity: Optional[float] = Field(default=None, ge=0)
    unit_price: Optional[float] = Field(default=None, ge=0)
    amount: Optional[float] = None


class ReceiptData(BaseModel):
    """Structured receipt record conforming to receipt_schema.json."""

    model_config = ConfigDict(extra="forbid")

    merchant_name: Optional[str] = None
    store_address: Optional[str] = None
    contact_info: Optional[str] = None
    receipt_number: Optional[str] = None
    date: Optional[str] = None
    time: Optional[str] = None
    items: list[ReceiptItem] = Field(default_factory=list)
    subtotal: Optional[float] = None
    discount: Optional[float] = Field(default=None, ge=0)
    tax: Optional[float] = Field(default=None, ge=0)
    total: Optional[float] = None
    payment_method: Optional[str] = None
    currency: Optional[str] = None

    @field_validator("date")
    @classmethod
    def validate_iso_date(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not DATE_PATTERN.match(value):
            raise ValueError(f"Date must be YYYY-MM-DD or null, got {value!r}")
        return value


def load_json_schema() -> dict:
    """Load the raw JSON schema contract from disk."""
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
