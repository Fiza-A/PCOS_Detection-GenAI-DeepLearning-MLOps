"""Import the public Kaggle PCOS dataset into GENAI/data/raw/PCOS_data.csv.

    python GENAI/src/import_dataset.py path/to/PCOS_data_without_infertility.xlsx
    python GENAI/src/import_dataset.py path/to/PCOS_data.csv

Source: "Polycystic ovary syndrome (PCOS)" by Prasoon Kottarathil on Kaggle
(file PCOS_data_without_infertility.xlsx, sheet "Full_new"; 541 rows x 45 columns).

Values are copied unchanged - no cleaning, so the Phase 1 audit sees the original data
(including the known 'a' in AMH and '1.99.' in beta-HCG). The only change is harmonising
one header spelling that differs between the Excel and CSV releases.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "GENAI" / "data" / "raw" / "PCOS_data.csv"
HEADER_FIXES = {"No. of aborptions": "No. of abortions"}
EXPECTED_SHAPE = (541, 45)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    source = Path(sys.argv[1])
    if not source.is_file():
        sys.exit(f"File not found: {source}")
    if source.suffix.lower() in (".xlsx", ".xls"):
        frame = pd.read_excel(source, sheet_name="Full_new")
    else:
        frame = pd.read_csv(source)
    frame = frame.rename(columns=HEADER_FIXES)
    if frame.shape != EXPECTED_SHAPE or "PCOS (Y/N)" not in frame:
        sys.exit(f"Unexpected dataset: shape {frame.shape}, expected {EXPECTED_SHAPE} with a 'PCOS (Y/N)' column.")
    if TARGET.exists():
        sys.exit(f"{TARGET} already exists; delete it first if you really want to replace the authoritative source.")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TARGET, index=False)
    print(f"Wrote {TARGET.relative_to(ROOT)}: {frame.shape[0]} rows x {frame.shape[1]} columns. Next: python run_pipeline.py")


if __name__ == "__main__":
    main()
