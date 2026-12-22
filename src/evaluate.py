"""Task 5: Evaluate baseline vs preprocessed OCR outputs against expected JSONs."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from src.schema import ReceiptData
from src.validator import validate_receipt_consistency

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXPECTED_DIR = REPO_ROOT / "nebula_dataset" / "expected_json"
DEFAULT_BASELINE_DIR = REPO_ROOT / "outputs" / "baseline"
DEFAULT_PREPROCESSED_DIR = REPO_ROOT / "outputs" / "preprocessed"
DEFAULT_REPORT_PATH = REPO_ROOT / "outputs" / "evaluation_report.json"

SCALAR_FIELDS = [
    "merchant_name",
    "store_address",
    "contact_info",
    "receipt_number",
    "date",
    "time",
    "subtotal",
    "discount",
    "tax",
    "total",
    "payment_method",
    "currency",
]

SROIE_EVAL_FIELDS = [
    "merchant_name",
    "store_address",
    "date",
    "total",
]

NUMERIC_TOLERANCE = 0.01


def _parse_expected_date(raw_date: Any) -> str | None:
    """Normalize SROIE/raw date strings into ISO YYYY-MM-DD."""
    if raw_date is None:
        return None
    text = re.sub(r"\s+", " ", str(raw_date).strip())
    if not text:
        return None

    formats = (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%d.%m.%Y",
        "%d/%m/%y",
        "%d-%m-%y",
        "%d.%m.%y",
        "%d %b %Y",
        "%d %B %Y",
        "%d-%b-%Y",
        "%d-%b-%y",
        "%d %b %y",
        "%m/%d/%Y",
        "%m-%d-%Y",
    )
    for fmt in formats:
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return text


def _parse_expected_total(raw_total: Any) -> float | None:
    """Normalize currency-prefixed or string totals (e.g. '$8.20', 'RM 9.00') to float."""
    if raw_total is None:
        return None
    if isinstance(raw_total, (int, float)):
        return round(float(raw_total), 2)
    cleaned = re.sub(r"[^0-9.\-]", "", str(raw_total).replace(",", ""))
    if not cleaned:
        return None
    try:
        return round(float(cleaned), 2)
    except ValueError:
        return None


def normalize_expected_record(raw: dict[str, Any]) -> tuple[dict[str, Any], list[str], str | None, bool]:
    """Convert either a schema-format or SROIE-format expected JSON into a common structure.

    Returns (expected_fields_dict, evaluated_scalar_fields, category, has_item_labels).
    """
    if "entities" in raw and isinstance(raw["entities"], dict):
        entities = raw["entities"]
        normalized = {
            "merchant_name": entities.get("company"),
            "store_address": entities.get("address"),
            "date": _parse_expected_date(entities.get("date")),
            "total": _parse_expected_total(entities.get("total")),
            "items": [],
        }
        return normalized, list(SROIE_EVAL_FIELDS), raw.get("category"), False

    return raw, list(SCALAR_FIELDS), raw.get("category"), True


def _normalize_text(value: str) -> str:
    """Collapse whitespace and lowercase for normalized text comparison."""
    return re.sub(r"\s+", " ", value.strip()).lower()


def _values_match(actual: Any, expected: Any, *, case_insensitive: bool = False) -> bool:
    """Compare two scalar receipt field values with optional case-insensitive strings."""
    if actual is None and expected is None:
        return True
    if actual is None or expected is None:
        return False
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return abs(float(actual) - float(expected)) <= NUMERIC_TOLERANCE
    if isinstance(expected, str) and isinstance(actual, str):
        if case_insensitive:
            return _normalize_text(actual) == _normalize_text(expected)
        return actual.strip() == expected.strip()
    return actual == expected


def _items_match(actual_item: dict, expected_item: dict) -> bool:
    """Check whether a single extracted line item matches expected (case-insensitive name)."""
    return all(
        _values_match(actual_item.get(k), expected_item.get(k), case_insensitive=True)
        for k in ("name", "quantity", "unit_price", "amount")
    )


def score_receipt(
    actual: dict | None,
    expected: dict,
    *,
    fields: list[str] | None = None,
    has_item_labels: bool = True,
) -> dict[str, Any]:
    """Score one predicted receipt JSON dict against its ground-truth JSON dict."""
    eval_fields = fields if fields is not None else SCALAR_FIELDS
    exp_items = expected.get("items", []) if has_item_labels else []

    if actual is None:
        return {
            "missing_prediction": True,
            "strict_matches": 0,
            "normalized_matches": 0,
            "scalar_total": len(eval_fields),
            "field_results": {f: False for f in eval_fields},
            "expected_items": len(exp_items),
            "extracted_items": 0,
            "exact_items": 0,
            "needs_review": True,
            "issues": ["missing prediction file"],
            "mismatches": {f: {"got": None, "expected": expected.get(f)} for f in eval_fields},
        }

    strict_matches = 0
    normalized_matches = 0
    field_results: dict[str, bool] = {}
    mismatches: dict[str, dict[str, Any]] = {}

    for field_name in eval_fields:
        got = actual.get(field_name)
        exp = expected.get(field_name)
        if _values_match(got, exp, case_insensitive=False):
            strict_matches += 1
        norm_ok = _values_match(got, exp, case_insensitive=True)
        field_results[field_name] = norm_ok
        if norm_ok:
            normalized_matches += 1
        else:
            mismatches[field_name] = {"got": got, "expected": exp}

    # Greedy 1-to-1 matching of line items against expected items (when labeled).
    act_items = actual.get("items", [])
    matched_indices: set[int] = set()
    exact_items = 0
    if has_item_labels:
        for exp_item in exp_items:
            for idx, act_item in enumerate(act_items):
                if idx not in matched_indices and _items_match(act_item, exp_item):
                    matched_indices.add(idx)
                    exact_items += 1
                    break

    validation = validate_receipt_consistency(ReceiptData.model_validate(actual))

    return {
        "missing_prediction": False,
        "strict_matches": strict_matches,
        "normalized_matches": normalized_matches,
        "scalar_total": len(eval_fields),
        "field_results": field_results,
        "expected_items": len(exp_items),
        "extracted_items": len(act_items),
        "exact_items": exact_items,
        "needs_review": validation.needs_review,
        "issues": validation.issues,
        "mismatches": mismatches,
    }


def _load_json_if_exists(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _pct(num: int, den: int) -> float:
    return round((num / den) * 100.0, 1) if den else 0.0


def evaluate_all(
    expected_dir: Path = DEFAULT_EXPECTED_DIR,
    baseline_dir: Path = DEFAULT_BASELINE_DIR,
    preprocessed_dir: Path = DEFAULT_PREPROCESSED_DIR,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Compare baseline and preprocessed outputs against all ground-truth JSONs."""
    expected_files = sorted(expected_dir.glob("*.json"))
    if not expected_files:
        raise FileNotFoundError(f"No ground-truth JSON files found in {expected_dir}")

    per_receipt: list[dict[str, Any]] = []
    seen_fields: list[str] = []
    any_item_labels = False

    def _new_bucket() -> dict[str, Any]:
        return {
            "receipts": 0,
            "strict_matches": 0,
            "normalized_matches": 0,
            "scalar_total": 0,
            "expected_items": 0,
            "extracted_items": 0,
            "exact_items": 0,
            "needs_review_count": 0,
            "field_hits": {},
            "field_totals": {},
        }

    totals = {mode: _new_bucket() for mode in ("baseline", "preprocessed")}
    by_category: dict[str, dict[str, dict[str, Any]]] = {}

    for exp_path in expected_files:
        receipt_id = exp_path.stem
        raw_expected = json.loads(exp_path.read_text(encoding="utf-8"))
        expected, eval_fields, category, has_items = normalize_expected_record(raw_expected)
        any_item_labels = any_item_labels or has_items
        for f in eval_fields:
            if f not in seen_fields:
                seen_fields.append(f)

        base_actual = _load_json_if_exists(baseline_dir / f"{receipt_id}.json")
        prep_actual = _load_json_if_exists(preprocessed_dir / f"{receipt_id}.json")

        base_score = score_receipt(
            base_actual, expected, fields=eval_fields, has_item_labels=has_items
        )
        prep_score = score_receipt(
            prep_actual, expected, fields=eval_fields, has_item_labels=has_items
        )

        if category:
            by_category.setdefault(
                category, {mode: _new_bucket() for mode in ("baseline", "preprocessed")}
            )

        for mode, s in (("baseline", base_score), ("preprocessed", prep_score)):
            buckets = [totals[mode]]
            if category:
                buckets.append(by_category[category][mode])
            for t in buckets:
                t["receipts"] += 1
                t["strict_matches"] += s["strict_matches"]
                t["normalized_matches"] += s["normalized_matches"]
                t["scalar_total"] += s["scalar_total"]
                t["expected_items"] += s["expected_items"]
                t["extracted_items"] += s["extracted_items"]
                t["exact_items"] += s["exact_items"]
                t["needs_review_count"] += 1 if s["needs_review"] else 0
                for f, ok in s["field_results"].items():
                    t["field_totals"][f] = t["field_totals"].get(f, 0) + 1
                    if ok:
                        t["field_hits"][f] = t["field_hits"].get(f, 0) + 1

        per_receipt.append(
            {
                "receipt_id": receipt_id,
                "category": category,
                "baseline": base_score,
                "preprocessed": prep_score,
            }
        )

    def _summarize_bucket(t: dict[str, Any]) -> dict[str, Any]:
        return {
            "receipts": t["receipts"],
            "scalar_strict_accuracy_pct": _pct(t["strict_matches"], t["scalar_total"]),
            "scalar_normalized_accuracy_pct": _pct(t["normalized_matches"], t["scalar_total"]),
            "strict_matches": t["strict_matches"],
            "normalized_matches": t["normalized_matches"],
            "scalar_total": t["scalar_total"],
            "extracted_items": t["extracted_items"],
            "exact_items": t["exact_items"],
            "expected_items": t["expected_items"],
            "item_exact_accuracy_pct": _pct(t["exact_items"], t["expected_items"]),
            "needs_review_count": t["needs_review_count"],
            "field_accuracy_pct": {
                f: _pct(t["field_hits"].get(f, 0), t["field_totals"].get(f, 0))
                for f in seen_fields
                if t["field_totals"].get(f, 0) > 0
            },
        }

    summary = {mode: _summarize_bucket(totals[mode]) for mode in ("baseline", "preprocessed")}
    category_summary = {
        cat: {mode: _summarize_bucket(modes[mode]) for mode in ("baseline", "preprocessed")}
        for cat, modes in by_category.items()
    }

    report = {
        "evaluated_fields": seen_fields,
        "has_item_labels": any_item_labels,
        "summary": summary,
        "by_category": category_summary,
        "per_receipt": per_receipt,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def print_report(report: dict[str, Any]) -> None:
    """Print a readable side-by-side baseline vs preprocessed comparison table."""
    b_sum = report["summary"]["baseline"]
    p_sum = report["summary"]["preprocessed"]
    eval_fields = report.get("evaluated_fields", SCALAR_FIELDS)
    has_items = report.get("has_item_labels", True)

    print("=== NEBULA Evaluation: Baseline vs Preprocessed ===\n")
    if has_items:
        print(
            f"{'Receipt':<14} {'Category':<11} {'Fields (Base -> Prep)':<24} "
            f"{'Items Exact (Base -> Prep)':<28} {'Review Flag (Prep)'}"
        )
        print("-" * 100)
    else:
        print(
            f"{'Receipt':<14} {'Category':<11} {'Fields (Base -> Prep)':<24} {'Review Flag (Prep)'}"
        )
        print("-" * 72)

    for row in report["per_receipt"]:
        rid = row["receipt_id"]
        cat = row.get("category") or "-"
        bs = row["baseline"]
        ps = row["preprocessed"]
        fields_col = (
            f"{bs['normalized_matches']:>2}/{bs['scalar_total']} -> "
            f"{ps['normalized_matches']:>2}/{ps['scalar_total']}"
        )
        review_col = "REVIEW" if ps["needs_review"] else "OK"
        if has_items:
            items_col = (
                f"{bs['exact_items']:>2}/{bs['expected_items']} -> "
                f"{ps['exact_items']:>2}/{ps['expected_items']}"
            )
            print(f"{rid:<14} {cat:<11} {fields_col:<24} {items_col:<28} {review_col}")
        else:
            print(f"{rid:<14} {cat:<11} {fields_col:<24} {review_col}")

    print("\n--- Overall Summary ---")
    print(
        f"Scalar fields (normalized): "
        f"{b_sum['normalized_matches']}/{b_sum['scalar_total']} ({b_sum['scalar_normalized_accuracy_pct']}%) "
        f"-> {p_sum['normalized_matches']}/{p_sum['scalar_total']} ({p_sum['scalar_normalized_accuracy_pct']}%)"
    )
    print(
        f"Scalar fields (strict):     "
        f"{b_sum['strict_matches']}/{b_sum['scalar_total']} ({b_sum['scalar_strict_accuracy_pct']}%) "
        f"-> {p_sum['strict_matches']}/{p_sum['scalar_total']} ({p_sum['scalar_strict_accuracy_pct']}%)"
    )
    if has_items:
        print(
            f"Line items (exact):         "
            f"{b_sum['exact_items']}/{b_sum['expected_items']} ({b_sum['item_exact_accuracy_pct']}%) "
            f"-> {p_sum['exact_items']}/{p_sum['expected_items']} ({p_sum['item_exact_accuracy_pct']}%)"
        )
    print(
        f"Flagged for human review:   "
        f"{b_sum['needs_review_count']}/{b_sum['receipts']} "
        f"-> {p_sum['needs_review_count']}/{p_sum['receipts']}"
    )

    by_cat = report.get("by_category") or {}
    if by_cat:
        print("\n--- Accuracy by Category (Normalized) ---")
        for cat, modes in by_cat.items():
            bc = modes["baseline"]
            pc = modes["preprocessed"]
            delta = round(
                pc["scalar_normalized_accuracy_pct"] - bc["scalar_normalized_accuracy_pct"], 1
            )
            print(
                f"  {cat:<12} ({pc['receipts']:>2} receipts)  "
                f"{bc['normalized_matches']:>2}/{bc['scalar_total']} ({bc['scalar_normalized_accuracy_pct']:>5.1f}%) -> "
                f"{pc['normalized_matches']:>2}/{pc['scalar_total']} ({pc['scalar_normalized_accuracy_pct']:>5.1f}%)  "
                f"({delta:+.1f}%)"
            )

    print("\n--- Field-by-Field Accuracy (Normalized) ---")
    for field_name in eval_fields:
        b_acc = b_sum["field_accuracy_pct"].get(field_name, 0.0)
        p_acc = p_sum["field_accuracy_pct"].get(field_name, 0.0)
        delta = round(p_acc - b_acc, 1)
        print(f"  {field_name:<16} {b_acc:>5.1f}% -> {p_acc:>5.1f}%  ({delta:+.1f}%)")

    print("\n--- Preprocessed Receipts Flagged for Review ---")
    flagged_any = False
    for row in report["per_receipt"]:
        ps = row["preprocessed"]
        if ps["issues"]:
            flagged_any = True
            print(f"  {row['receipt_id']}:")
            for issue in ps["issues"]:
                print(f"    - {issue}")
    if not flagged_any:
        print("  None — all receipts passed internal consistency checks.")


def main() -> None:
    report = evaluate_all()
    print_report(report)
    print(f"\nSaved JSON report to {DEFAULT_REPORT_PATH}")


if __name__ == "__main__":
    main()
