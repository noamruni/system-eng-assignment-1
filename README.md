# system-eng-assignment-1

HW1 — LLM-Based News Article Classification

## Setup

```bash
pip install -r requirements.txt
```

## Prepare dataset (run once)

Download `prepare_dataset.py` and `gt.py` from the course gist and place them in the repo root, then run:

```bash
pip install datasets
python prepare_dataset.py   # generates articles.txt (30 articles)
```

Verify `articles.txt` contains 30 numbered lines before continuing.

## Run

```bash
python hw1.py
```

Generates three output files in the current directory:
- `classifications.txt` — per-article classifications at temperatures 0, 0.5, 0.9
- `majority_voting.txt` — majority voting results for 3 prompt techniques
- `statistics.txt` — accuracy, precision, recall, and F1 statistics

## Submit

```bash
python submit.py   # creates hw1_209087634.zip
```
