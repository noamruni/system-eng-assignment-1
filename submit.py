"""
Creates hw1_209087634.zip with all required submission files.
Run hw1.py first to generate the output files, then: python submit.py
"""

import os
import sys
import zipfile

STUDENT_ID = "209087634"
ZIP_NAME = f"hw1_{STUDENT_ID}.zip"

REQUIRED = [
    "hw1.py",
    "requirements.txt",
    "partners.txt",
    "classifications.txt",
    "majority_voting.txt",
    "statistics.txt",
]

OPTIONAL = ["gt.py"]

missing = [f for f in REQUIRED if not os.path.isfile(f)]
if missing:
    print("ERROR: missing required files:")
    for f in missing:
        print(f"  {f}")
    sys.exit(1)

with zipfile.ZipFile(ZIP_NAME, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in REQUIRED + [f for f in OPTIONAL if os.path.isfile(f)]:
        zf.write(f)
        print(f"  added {f}")

print(f"\nCreated {ZIP_NAME} ({os.path.getsize(ZIP_NAME):,} bytes)")
