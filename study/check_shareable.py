"""Check that a folder holds only shareable, aggregate study outputs before you commit or archive it.

Usage:  python check_shareable.py [folder]        (default: the folder this script is in)

The check looks at file names, folder names, sizes and CSV header rows only; it never reads the
contents of encounter-level files. It exits with status 1 when anything needs attention.
"""
import csv
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
BLOCKED_SUFFIXES = {".parquet", ".pkl", ".pickle", ".feather", ".npy", ".npz", ".db", ".sqlite"}
BLOCKED_FOLDERS = {"cohorts", "panel", "cache", "synthetic_sources"}
BLOCKED_NAMES = re.compile(r"encounter_metrics|_cohort\b", re.I)
ID_COLUMNS = re.compile(r"^(subject_id|hadm_id|stay_id|icustay_id|patientunitstayid|patienthealthsystemstayid|"
                        r"uniquepid|inpatient_number|patient_id|encounter_id|person_id|visit_occurrence_id)$", re.I)
MAX_MB = 50

problems = []
for path in sorted(ROOT.rglob("*")):
    rel = path.relative_to(ROOT)
    if any(part.startswith(".") for part in rel.parts):
        continue
    if path.is_dir():
        if path.name in BLOCKED_FOLDERS and any(path.iterdir()):
            problems.append(f"{rel}/: folder of encounter-level working files")
        continue
    if path.suffix.lower() in BLOCKED_SUFFIXES:
        problems.append(f"{rel}: {path.suffix} files are not shared")
    elif BLOCKED_NAMES.search(path.name):
        problems.append(f"{rel}: encounter-level file name")
    elif path.stat().st_size > MAX_MB * 1e6:
        problems.append(f"{rel}: larger than {MAX_MB} MB")
    elif path.suffix.lower() == ".csv":
        with open(path, newline="", encoding="utf-8", errors="replace") as fh:
            header = next(csv.reader(fh), [])
        ids = [h for h in header if ID_COLUMNS.match(h.strip())]
        if ids:
            problems.append(f"{rel}: identifier column(s) {ids}")

if problems:
    print(f"{len(problems)} item(s) need attention in {ROOT}:")
    print("\n".join(f"  - {p}" for p in problems))
    sys.exit(1)
print(f"OK: no encounter-level files, folders or identifier columns found in {ROOT}")
