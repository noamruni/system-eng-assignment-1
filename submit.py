"""
Creates hw1_209087634.zip with all required submission files.
Output files (classifications.txt, majority_voting.txt, statistics.txt) are
read from the output/ directory and stored at the ZIP root, as required by the
assignment.
Run from the repo root: python submit.py
"""

import os
import sys
import zipfile

STUDENT_ID = "209087634"
ZIP_NAME = f"hw1_{STUDENT_ID}.zip"

# Files taken from the repo root
ROOT_FILES = [
    "hw1.py",
    "requirements.txt",
    "partners.txt",
]

# Output files live in output/ but must be zipped without the subdirectory
OUTPUT_FILES = [
    "classifications.txt",
    "majority_voting.txt",
    "statistics.txt",
]

# Optional: include if present
OPTIONAL_ROOT = [
    "gt.py",
]

# Validate everything exists before creating the zip
missing = []
for f in ROOT_FILES:
    if not os.path.isfile(f):
        missing.append(f)
for f in OUTPUT_FILES:
    if not os.path.isfile(os.path.join("output", f)):
        missing.append(os.path.join("output", f))

if missing:
    print("ERROR: missing required files:")
    for f in missing:
        print(f"  {f}")
    sys.exit(1)

with zipfile.ZipFile(ZIP_NAME, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in ROOT_FILES:
        zf.write(f)
        print(f"  added {f}")
    for f in OUTPUT_FILES:
        zf.write(os.path.join("output", f), arcname=f)
        print(f"  added output/{f} → {f}")
    for f in OPTIONAL_ROOT:
        if os.path.isfile(f):
            zf.write(f)
            print(f"  added {f}")

print(f"\nCreated {ZIP_NAME} ({os.path.getsize(ZIP_NAME):,} bytes)")
