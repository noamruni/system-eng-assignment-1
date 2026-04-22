"""
Creates hw1_209087634.zip with all required submission files.
Generates requirements.txt from pyproject.toml, then run: python submit.py
"""

import os
import re
import shutil
import sys
import tempfile
import tomllib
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

# ─── Generate requirements.txt from pyproject.toml (source of truth) ──────────

with open("pyproject.toml", "rb") as f:
    pyproject = tomllib.load(f)

deps = pyproject["project"]["dependencies"]
with open("requirements.txt", "w") as f:
    f.write("\n".join(deps) + "\n")
print(f"requirements.txt generated from pyproject.toml ({len(deps)} dependencies)")

# ─── Build ZIP ────────────────────────────────────────────────────────────────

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

# ─── Verify ZIP contents ──────────────────────────────────────────────────────

def verify_zip(zip_path: str, temp_dir: str) -> None:
    PASS = "\033[92mPASS\033[0m"
    FAIL = "\033[91mFAIL\033[0m"
    errors = []

    def check(label: str, condition: bool, detail: str = "") -> None:
        if condition:
            print(f"  {PASS}  {label}")
        else:
            msg = f"{label}" + (f" — {detail}" if detail else "")
            print(f"  {FAIL}  {msg}")
            errors.append(msg)

    print(f"\nVerifying {zip_path} ...")

    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(temp_dir)

    names = os.listdir(temp_dir)

    # 1. Required files present
    for f in REQUIRED:
        check(f"required file present: {f}", f in names)

    # 2. articles.txt must NOT be included
    check("articles.txt not in ZIP", "articles.txt" not in names,
          "graders generate it themselves")

    # 3. hw1.py — comment block with Name, ID, Email
    hw1 = open(os.path.join(temp_dir, "hw1.py"), encoding="utf-8").read()
    check("hw1.py has # Name:",  bool(re.search(r"#\s*Name:", hw1)))
    check("hw1.py has # ID:",    bool(re.search(r"#\s*ID:", hw1)))
    check("hw1.py has # Email:", bool(re.search(r"#\s*Email:", hw1)))
    check("hw1.py email is runi address",
          "post.runi.ac.il" in hw1 or "runi.ac.il" in hw1)

    # 4. requirements.txt — non-empty, one dep per line, no blank lines
    req_lines = [l.strip() for l in
                 open(os.path.join(temp_dir, "requirements.txt")).readlines()
                 if l.strip()]
    check("requirements.txt is non-empty", len(req_lines) > 0)
    check("requirements.txt has openai",
          any("openai" in l for l in req_lines))
    check("requirements.txt has python-dotenv",
          any("python-dotenv" in l for l in req_lines))

    # 5. partners.txt — contains student ID
    partners = open(os.path.join(temp_dir, "partners.txt")).read()
    check("partners.txt contains student ID", STUDENT_ID in partners)

    # 6. classifications.txt — 30 articles, each with 3 temperatures
    clf_text = open(os.path.join(temp_dir, "classifications.txt")).read()
    article_blocks = re.findall(r"^(\d+):$", clf_text, re.MULTILINE)
    check("classifications.txt has 30 articles", len(article_blocks) == 30,
          f"found {len(article_blocks)}")
    temp_lines = re.findall(r"^(?:0|0\.5|0\.9): \S+", clf_text, re.MULTILINE)
    check("classifications.txt has 90 temperature lines (30×3)",
          len(temp_lines) == 90, f"found {len(temp_lines)}")

    # 7. majority_voting.txt — 3 prompts, 30 articles each, majority vote lines
    mv_text = open(os.path.join(temp_dir, "majority_voting.txt")).read()
    prompt_headers = re.findall(r"^(zero-shot|few-shot|chain-of-thought):$",
                                mv_text, re.MULTILINE)
    check("majority_voting.txt has 3 prompt sections",
          len(prompt_headers) == 3, f"found {prompt_headers}")
    mv_lines = re.findall(r"^majority vote: .+", mv_text, re.MULTILINE)
    check("majority_voting.txt has 90 majority-vote lines (3×30)",
          len(mv_lines) == 90, f"found {len(mv_lines)}")

    # 8. statistics.txt — 4 section headers present
    stats_text = open(os.path.join(temp_dir, "statistics.txt")).read()
    for section in ["Section 1", "Section 2", "Section 3", "Section 4"]:
        check(f"statistics.txt has {section}",
              section in stats_text)
    check("statistics.txt has average f1",
          "average f1:" in stats_text)

    # Summary
    print()
    if errors:
        print(f"  {len(errors)} check(s) failed:")
        for e in errors:
            print(f"    - {e}")
        sys.exit(1)
    else:
        print(f"  All checks passed.")


temp_dir = tempfile.mkdtemp(prefix="verify_", dir=os.path.dirname(os.path.abspath(__file__)))
print(f"Created temporary directory {temp_dir} for verification.")
try:
    verify_zip(ZIP_NAME, temp_dir)
except Exception as e:
    print(f"ERROR during verification: {e}")
    sys.exit(1)
finally:
    shutil.rmtree(temp_dir, ignore_errors=True)
