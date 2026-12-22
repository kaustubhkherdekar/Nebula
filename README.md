# GENESIS 2.0 — NEBULA
## Intelligent Receipt Processing & Verification System

A modular, open-source Python pipeline that reads printed/scanned receipt images, extracts structured JSON, validates consistency, and flags uncertain results for human review.

## Current Status (Week 1)
- [x] Task 1: Project initialization, virtual environment, dependencies, JSON schema
- [x] Task 2: Dataset preparation (3–5 starter fictional receipts → 20+ labelled samples)
- [x] Task 3: Baseline OCR & field extraction (no preprocessing)
- [x] Task 4: OpenCV preprocessing module
- [x] Task 5: Evaluation module (baseline vs preprocessed)
- [x] Task 6: Integrated pipeline & testing

## Prerequisites (External Tools)
1. **Python 3.11+** — `python --version`
2. **Git** (for team collaboration) — `git --version`
   - Windows install: `winget install --id Git.Git -e --source winget`
3. **Tesseract OCR** (the OCR engine called by `pytesseract`) — `tesseract --version`
   - Windows install: `winget install --id UB-Mannheim.TesseractOCR -e --source winget`
   - After installing, verify `tesseract.exe` is in your `PATH` (typically `C:\Program Files\Tesseract-OCR`).

## Setup Instructions (Windows PowerShell)

```powershell
# 1. Open the project folder
cd Nebula

# 2. Create a virtual environment (only once)
python -m venv .venv

# 3. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 4. Install Python dependencies
pip install -r requirements.txt
```

## Project Structure

```text
Nebula/
├── nebula_dataset/
│   ├── images/          # Original SROIE receipt images (never modify)
│   └── expected_json/   # Ground-truth SROIE JSON files (clean / difficult / modified)
├── schemas/
│   └── receipt_schema.json   # Shared JSON schema contract
├── src/                 # Processing modules (added task by task)
├── outputs/
│   ├── baseline/        # Baseline OCR results (no preprocessing)
│   └── preprocessed/    # Preprocessed OCR results
├── tests/               # pytest test suite
├── .gitignore
├── requirements.txt
└── README.md
```

## Usage

### Run Baseline OCR (Task 3 — no preprocessing)
```powershell
.\.venv\Scripts\python.exe -m src.baseline
```
Outputs are written to `outputs/baseline/` as `<receipt_id>_raw.txt` and `<receipt_id>.json` (ignored by Git).

### Run Preprocessed OCR (Task 4 — OpenCV + Tesseract)
```powershell
.\.venv\Scripts\python.exe -m src.preprocessed_pipeline
```
Outputs are written to `outputs/preprocessed/` as `<receipt_id>_preprocessed.png`, `<receipt_id>_raw.txt`, and `<receipt_id>.json` (ignored by Git).

### Run Evaluation (Task 5 — baseline vs preprocessed)
```powershell
.\.venv\Scripts\python.exe -m src.evaluate
```
Prints a comparison table and saves `outputs/evaluation_report.json` (ignored by Git).

### Run Full Integrated Pipeline (Task 6 — baseline + preprocessed + evaluation)
```powershell
.\.venv\Scripts\python.exe -m src.pipeline
```

Run on a single receipt image:
```powershell
.\.venv\Scripts\python.exe -m src.pipeline --image nebula_dataset/images/receipt_16.jpg
```

### Run Automated Tests (`pytest`)
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Important Rules
- Do **not** commit real personal or payment receipts to this repository.
- Never modify original images inside `nebula_dataset/images/`.
- Missing or unreadable fields must be represented as `null`, never invented.
