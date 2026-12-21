"""Task 5: Evaluate baseline vs preprocessed OCR outputs against expected JSONs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.schema import ReceiptData
from src.validator import validate_receipt_consistency

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXPECTED_DIR = REPO_ROOT / "dataset" / "expected"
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

NUMERIC_TOLERANCE = 0.01


def _values_match(actual: Any, expected: Any, *, case_insensitive: bool = False) -> bool:
    """Compare two scalar receipt field values with optional case-insensitive strings."""
    if actual is None and expected is None:
        return True
    if actual is None or expected is None:
        return False
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return abs(float(actual) - float(expected)) <= NUMERIC_TOLERANCE
    if isinstance(expected, str) and isinstance(actual, str):
        a, e = actual.strip(), expected.strip()
        return a.lower() == e.lower() if case_insensitive else a == e
    return actual == expected


def _items_match(actual_item: dict, expected_item: dict) -> bool:
    """Check whether a single extracted line item matches expected (case-insensitive name)."""
    return all(
        _values_match(actual_item.get(k), expected_item.get(k), case_insensitive=True)
        for k in ("name", "quantity", "unit_price", "amount")
    )


def score_receipt(actual: dict | None, expected: dict) -> dict[str, Any]:
    """Score one predicted receipt JSON dict against its ground-truth JSON dict."""
    if actual is None:
        return {
            "missing_prediction": True,
            "strict_matches": 0,
            "normalized_matches": 0,
            "scalar_total": len(SCALAR_FIELDS),
            "field_results": {f: False for f in SCALAR_FIELDS},
            "expected_items": len(expected["items"]),
            "extracted_items": 0,
            "exact_items": 0,
            "needs_review": True,
            "issues": ["missing prediction file"],
            "mismatches": {f: {"got": None, "expected": expected[f]} for f in SCALAR_FIELDS},
        }

    strict_matches = 0
    normalized_matches = 0
    field_results: dict[str, bool] = {}
    mismatches: dict[str, dict[str, Any]] = {}

    for field_name in SCALAR_FIELDS:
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

    # Greedy 1-to-1 matching of line items against expected items.
    exp_items = expected.get("items", [])
    act_items = actual.get("items", [])
    matched_indices: set[int] = set()
    exact_items = 0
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
        "scalar_total": len(SCALAR_FIELDS),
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
    totals = {
        mode: {
            "strict_matches": 0,
            "normalized_matches": 0,
            "scalar_total": 0,
            "expected_items": 0,
            "extracted_items": 0,
            "exact_items": 0,
            "needs_review_count": 0,
            "field_hits": {f: 0 for f in SCALAR_FIELDS},
        }
        for mode in ("baseline", "preprocessed")
    }

    for exp_path in expected_files:
        receipt_id = exp_path.stem
        expected = json.loads(exp_path.read_text(encoding="utf-8"))

        base_actual = _load_json_if_exists(baseline_dir / f"{receipt_id}.json")
        prep_actual = _load_json_if_exists(preprocessed_dir / f"{receipt_id}.json")

        base_score = score_receipt(base_actual, expected)
        prep_score = score_receipt(prep_actual, expected)

        for mode, s in (("baseline", base_score), ("preprocessed", prep_score)):
            t = totals[mode]
            t["strict_matches"] += s["strict_matches"]
            t["normalized_matches"] += s["normalized_matches"]
            t["scalar_total"] += s["scalar_total"]
            t["expected_items"] += s["expected_items"]
            t["extracted_items"] += s["extracted_items"]
            t["exact_items"] += s["exact_items"]
            t["needs_review_count"] += 1 if s["needs_review"] else 0
            for f, ok in s["field_results"].items():
                if ok:
                    t["field_hits"][f] += 1

        per_receipt.append(
            {
                "receipt_id": receipt_id,
                "baseline": base_score,
                "preprocessed": prep_score,
            }
        )

    def _pct(num: int, den: int) -> float:
        return round((num / den) * 100.0, 1) if den else 0.0

    summary = {}
    for mode in ("baseline", "preprocessed"):
        t = totals[mode]
        summary[mode] = {
            "receipts": len(expected_files),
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
                f: _pct(hits, len(expected_files)) for f, hits in t["field_hits"].items()
            },
        }

    report = {
        "summary": summary,
        "per_receipt": per_receipt,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def print_report(report: dict[str, Any]) -> None:
    """Print a readable side-by-side baseline vs preprocessed comparison table."""
    b_sum = report["summary"]["baseline"]
    p_sum = report["summary"]["preprocessed"]

    print("=== NEBULA Evaluation: Baseline vs Preprocessed ===\n")
    print(f"{'Receipt':<14} {'Fields (Base -> Prep)':<24} {'Items Exact (Base -> Prep)':<28} {'Review Flag (Prep)'}")
    print("-" * 88)
    for row in report["per_receipt"]:
        rid = row["receipt_id"]
        bs = row["baseline"]
        ps = row["preprocessed"]
        fields_col = (
            f"{bs['normalized_matches']:>2}/{bs['scalar_total']} -> "
            f"{ps['normalized_matches']:>2}/{ps['scalar_total']}"
        )
        items_col = (
            f"{bs['exact_items']:>2}/{bs['expected_items']} -> "
            f"{ps['exact_items']:>2}/{ps['expected_items']}"
        )
        review_col = "REVIEW" if ps["needs_review"] else "OK"
        print(f"{rid:<14} {fields_col:<24} {items_col:<28} {review_col}")

    print("\n--- Overall Summary ---")
    print(
        f"Scalar fields (exact/case-insens): "
        f"{b_sum['normalized_matches']}/{b_sum['scalar_total']} ({b_sum['scalar_normalized_accuracy_pct']}%) "
        f"-> {p_sum['normalized_matches']}/{p_sum['scalar_total']} ({p_sum['scalar_normalized_accuracy_pct']}%)"
    )
    print(
        f"Scalar fields (strict):            "
        f"{b_sum['strict_matches']}/{b_sum['scalar_total']} ({b_sum['scalar_strict_accuracy_pct']}%) "
        f"-> {p_sum['strict_matches']}/{p_sum['scalar_total']} ({p_sum['scalar_strict_accuracy_pct']}%)"
    )
    print(
        f"Line items (all 4 fields exact):   "
        f"{b_sum['exact_items']}/{b_sum['expected_items']} ({b_sum['item_exact_accuracy_pct']}%) "
        f"-> {p_sum['exact_items']}/{p_sum['expected_items']} ({p_sum['item_exact_accuracy_pct']}%)"
    )
    print(
        f"Flagged for human review:          "
        f"{b_sum['needs_review_count']}/{b_sum['receipts']} "
        f"-> {p_sum['needs_review_count']}/{p_sum['receipts']}"
    )

    print("\n--- Field-by-Field Accuracy (Case-Insensitive) ---")
    for field_name in SCALAR_FIELDS:
        b_acc = b_sum["field_accuracy_pct"][field_name]
        p_acc = p_sum["field_accuracy_pct"][field_name]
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
