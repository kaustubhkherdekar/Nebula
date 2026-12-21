# GENESIS 2.0 — NEBULA
## Intelligent Receipt Processing & Verification System

A modular, open-source Python pipeline that reads printed/scanned receipt images, extracts structured JSON, validates consistency, and flags uncertain results for human review.

## Current Status (Week 1)
- [x] Task 1: Project initialization, virtual environment, dependencies, JSON schema
- [ ] Task 2: Dataset preparation (3–5 starter fictional receipts → 20+ labelled samples)
- [ ] Task 3: Baseline OCR & field extraction (no preprocessing)
- [ ] Task 4: OpenCV preprocessing module
- [ ] Task 5: Evaluation module (baseline vs preprocessed)
- [ ] Task 6: Integrated pipeline & testing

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
├── dataset/
│   ├── images/          # Original receipt images (never modify)
│   └── expected/        # Manually verified ground-truth JSON files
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

## Important Rules
- Do **not** commit real personal or payment receipts to this repository.
- Never modify original images inside `dataset/images/`.
- Missing or unreadable fields must be represented as `null`, never invented.
