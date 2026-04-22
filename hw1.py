# Name: Noam Adda
# ID: 209087634
# Email: noam.adda@post.runi.ac.il

import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

load_dotenv()

try:
    from gt import correct_category, get_correct_category
except ImportError:
    correct_category = get_correct_category = None  # gt.py not yet present

# ─── API Setup ────────────────────────────────────────────────────────────────

MODEL = os.environ.get("OPENAI_MODEL", "gpt-4.1-mini")
ENDPOINT = os.environ["OPENAI_API_BASE"]
API_KEY = os.environ["OPENAI_API_KEY"]

client = OpenAI(api_key=API_KEY,
                 base_url=ENDPOINT)


# ─── Display ──────────────────────────────────────────────────────────────────

GREEN = "\033[92m"
RED   = "\033[91m"
RESET = "\033[0m"

# ─── Classification ───────────────────────────────────────────────────────────

CATEGORIES = ["world", "sports", "business", "sci/tech"]

# Extra patterns per category for when the LLM doesn't respond with the exact label.
# The category name itself is always checked first; aliases are fallbacks.
CATEGORY_ALIASES: dict[str, list[str]] = {
    "world":    [r"\binternational\b", r"\bglobal\b", r"\bpolitics\b", r"\bgovernment\b"],
    "sports":   [r"\bsport\b", r"\bathlet\w+"],
    "business": [r"\bfinance\b", r"\beconom\w+", r"\bmarket\b"],
    "sci/tech": [r"sci[\s/]tech", r"\btechnology\b", r"\btech\b", r"\bscience\b", r"\bscientific\b"],
}

TEMPERATURES = [0, 0.5, 0.9]

CLASSIFICATION_SYSTEM_PROMPT = (
    "You are a news article classifier. "
    "Classify the article into exactly one of these four categories: "
    "world, sports, business, sci/tech. "
    "Reply with ONLY the category name — no punctuation, no explanation."
)
CLASSIFICATION_USER_PROMPT = "Article: {article}\nCategory:"


# ─── LLM Call ─────────────────────────────────────────────────────────────────

CALL_TIMEOUT   = 30  # seconds per API call
PART2_WORKERS  = 15  # concurrent threads for Part 2 majority-voting calls

def call_llm(system_prompt: str, user_prompt: str, temperature: float, max_tokens: int = 20) -> str:
    """Call the Azure OpenAI chat API and return the response text.

    max_tokens defaults to 20 — enough for a single category label.
    Pass a higher value (e.g. 500) for chain-of-thought calls.
    Times out after CALL_TIMEOUT seconds.
    Retries up to 3 times on RateLimitError with exponential back-off.
    Returns '[API error]' on any non-recoverable failure.
    """
    for attempt in range(4):
        try:
            completion = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                model=MODEL,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=CALL_TIMEOUT,
            )
            return completion.choices[0].message.content
        except RateLimitError:
            if attempt < 3:
                wait = 2 ** attempt  # 1 s, 2 s, 4 s
                time.sleep(wait)
                continue
            print("    [warning] API error: RateLimitError (giving up)")
            return "[API error]"
        except Exception as e:
            # Azure content filter, timeout, or other API errors — return placeholder
            # so extract_category produces "unknown" as required by the assignment.
            print(f"    [warning] API error: {type(e).__name__}")
            return "[API error]"


def zero_shot_prompt(article_text: str) -> tuple[str, str]:
    """Return (system, user) tuple for the zero-shot classification prompt."""
    return CLASSIFICATION_SYSTEM_PROMPT, CLASSIFICATION_USER_PROMPT.format(article=article_text)


def classify_article(article_text: str, temperature: float) -> tuple[str, str]:
    """Classify one article using the zero-shot prompt; returns (category, raw_response)."""
    raw = call_llm(*zero_shot_prompt(article_text), temperature)
    return extract_category(raw), raw


# ─── Response Parsing ─────────────────────────────────────────────────────────

def extract_category(response: str) -> str:
    """Return the matching CATEGORIES label, or 'unknown'.

    For each category, checks the exact name (with word boundaries) first,
    then falls back to CATEGORY_ALIASES patterns.
    Adding a new category only requires updating CATEGORIES and CATEGORY_ALIASES.
    """
    text = response.strip().lower()
    for cat in CATEGORIES:
        # rf"\b{re.escape(cat)}\b" adds word boundaries so "worldwide" doesn't
        # match "world" and "sportsman" doesn't match "sports".
        patterns = [rf"\b{re.escape(cat)}\b"] + CATEGORY_ALIASES.get(cat, [])
        if any(re.search(p, text) for p in patterns):
            return cat
    return "unknown"


def extract_cot_category(response):
    """Extract the final category label from a chain-of-thought response."""
    lines = response.lower().split('\n')

    # Scan lines in reverse; prefer lines with an explicit final-answer marker
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        match = re.search(
            r'(?:final\s+answer|category|classification|answer)\s*[:\-]\s*([\w/\s]+)',
            line,
        )
        if match:
            candidate = match.group(1).strip()
            cat = extract_category(candidate)
            if cat != "unknown":
                return cat
        cat = extract_category(line)
        if cat != "unknown":
            return cat

    return extract_category(response)


# ─── Prompts (Part 2) ─────────────────────────────────────────────────────────

# --- Few-shot ---

_FEW_SHOT_EXAMPLES = """\
Below are four labeled examples (one per category):

Example 1 – category: world
Article: The United Nations Security Council convened an emergency session on Monday to \
address the escalating cross-border tensions, with envoys urging an immediate ceasefire \
and the deployment of international peacekeepers.
Category: world

Example 2 – category: sports
Article: The visiting team staged a dramatic comeback in the final two minutes, netting \
twice to clinch the championship in front of a capacity crowd. The victory ends a \
decade-long trophy drought for the club.
Category: sports

Example 3 – category: business
Article: Shares of the electric-vehicle maker surged 11 percent on Tuesday after the \
company reported record quarterly deliveries and raised its annual guidance, citing \
robust demand across European and Asian markets.
Category: business

Example 4 – category: sci/tech
Article: Researchers at the university have developed an AI-powered tool that detects \
early-stage pancreatic cancer from a routine blood test with 94 percent accuracy, \
significantly outperforming existing clinical screening methods.
Category: sci/tech

Now classify the following article:"""


def few_shot_prompt(article_text):
    user = f"{_FEW_SHOT_EXAMPLES}\n\nArticle: {article_text}\nCategory:"
    return CLASSIFICATION_SYSTEM_PROMPT, user


# --- Chain-of-thought ---

_COT_SYS = (
    "You are a news article classifier. "
    "Classify the article into exactly one of: world, sports, business, sci/tech. "
    "Think step by step, then end your response with exactly: "
    "'Final answer: <category>' on its own line."
)


def cot_prompt(article_text):
    return _COT_SYS, f"Article: {article_text}"


# Maps prompt name → (prompt function, extraction function)
PROMPTS = {
    "zero-shot":        (zero_shot_prompt, extract_category),
    "few-shot":         (few_shot_prompt,  extract_category),
    "chain-of-thought": (cot_prompt,       extract_cot_category),
}


# ─── Part 1 ───────────────────────────────────────────────────────────────────

def _fmt_temp(t):
    """Format temperature as '0', '0.5', '0.9' (drop trailing .0)."""
    return str(int(t)) if t == int(t) else str(t)


def run_part1(articles):
    """Returns {article_num: {temp: (category, raw_response)}}"""
    results = {}
    for num, text in articles:
        print(f"  [Part 1] article {num} ...")
        results[num] = {temp: classify_article(text, temp) for temp in TEMPERATURES}


    print()
    for temp in TEMPERATURES:
        correct = sum(
            1 for num, _ in articles
            if results[num][temp][0] == get_correct_category(num)
        )
        score = correct / len(articles) * 100
        color = GREEN if score >= 80 else RED
        print(f"  Temp {_fmt_temp(temp):>3}  {color}{score:.1f}%  ({correct}/{len(articles)}){RESET}")
    print()
    return results


def write_classifications(results: dict, articles: list, path: str) -> None:
    """Write Part 1 results to classifications.txt in the required format."""
    with open(path, "w", encoding="utf-8") as f:
        for num, _ in articles:
            f.write(f"{num}:\n")
            for temp in TEMPERATURES:
                cat, raw = results[num][temp]
                resp_line = raw.replace('\n', ' ').strip()
                f.write(f"{_fmt_temp(temp)}: {cat}\n")
                f.write(f"LLM response: {resp_line}\n")


# ─── Part 2 ───────────────────────────────────────────────────────────────────

def majority_vote(votes: list[str]) -> str:
    """Return the category with ≥3 votes out of 5, or 'no majority'."""
    counts = Counter(votes)
    top_cat, top_count = counts.most_common(1)[0]
    return top_cat if top_count >= 3 else "no majority"


def _single_vote(prompt_fn, extract_fn, text: str, tokens: int) -> str:
    """One LLM call for majority voting; returns extracted category."""
    return extract_fn(call_llm(*prompt_fn(text), temperature=0.5, max_tokens=tokens))


def run_part2(articles):
    """Run 5-call majority voting for each prompt in PROMPTS at temperature 0.5.

    All 30 × 5 calls per prompt are submitted concurrently via a thread pool
    (PART2_WORKERS threads), reducing wall time by ~10–15×.

    Returns {prompt_name: {article_num: {"calls": [cat, ...], "majority": cat_or_no_majority}}}
    """
    results = {}
    for prompt_name, (prompt_fn, extract_fn) in PROMPTS.items():
        print(f"  [Part 2] prompt={prompt_name} ...")
        tokens = 500 if prompt_name == "chain-of-thought" else 20
        workers = 5 if prompt_name == "chain-of-thought" else PART2_WORKERS

        results[prompt_name] = {}
        # Submit all 30 × 5 = 150 calls at once; tag each future with (num, call_idx)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_single_vote, prompt_fn, extract_fn, text, tokens): (num, i)
                for num, text in articles
                for i in range(5)
            }

            # Collect into {num: [None]*5} and fill as futures complete
            raw: dict[int, list] = {num: [None] * 5 for num, _ in articles}
            for future in as_completed(futures):
                num, i = futures[future]
                raw[num][i] = future.result()
                done = sum(v is not None for v in raw[num])
                if done == 5:
                    mv = majority_vote(raw[num])
                    print(f"    article {num} ... {mv}")
                    results[prompt_name][num] = {"calls": raw[num], "majority": mv}


    print()
    for prompt_name in PROMPTS:
        correct = sum(
            1 for num, _ in articles
            if results[prompt_name][num]["majority"] == get_correct_category(num)
        )
        score = correct / len(articles) * 100
        color = GREEN if score >= 80 else RED
        print(f"  {prompt_name:<20} {color}{score:.1f}%  ({correct}/{len(articles)}){RESET}")
    print()
    return results


def write_majority_voting(results: dict, articles: list, path: str) -> None:
    """Write Part 2 majority-voting results to majority_voting.txt in the required format."""
    with open(path, "w", encoding="utf-8") as f:
        for prompt_name in PROMPTS:
            f.write(f"{prompt_name}:\n")
            for num, _ in articles:
                f.write(f"{num}:\n")
                data = results[prompt_name][num]
                for i, cat in enumerate(data["calls"], 1):
                    f.write(f"call {i}: {cat}\n")
                f.write(f"majority vote: {data['majority']}\n")


# ─── Part 3 ───────────────────────────────────────────────────────────────────

def run_part3(articles: list, part1_results: dict, part2_results: dict) -> dict:
    """Compute all statistics for statistics.txt.

    Returns a dict with keys: article_nums, n, per_article, temp_correct,
    total_correct, total_possible, mv_correct_count, prompt_accuracy,
    best_prompt, best_temp, metrics (precision/recall/F1 per category), avg_f1.
    """
    article_nums = [num for num, _ in articles]
    n = len(article_nums)

    # Section 1: per-article correctness across the 3 Part-1 temperatures
    per_article = {}
    for num in article_nums:
        correct_count = sum(
            1 for temp in TEMPERATURES
            if correct_category(num, part1_results[num][temp][0])
        )
        # majority voting over the 3 responses: correct if at least 2/3 are right
        per_article[num] = {
            "correct_count":   correct_count,
            "majority_correct": correct_count >= 2,
        }

    # Section 2: per-temperature accuracy + overall
    temp_correct = {
        temp: sum(
            1 for num in article_nums
            if correct_category(num, part1_results[num][temp][0])
        )
        for temp in TEMPERATURES
    }
    total_correct = sum(temp_correct.values())
    mv_correct_count = sum(
        1 for num in article_nums if per_article[num]["majority_correct"]
    )

    # Section 3: prompt comparison from Part 2
    prompt_accuracy = {
        pname: sum(
            1 for num in article_nums
            if correct_category(num, part2_results[pname][num]["majority"])
        )
        for pname in PROMPTS
    }
    best_prompt = max(prompt_accuracy, key=lambda p: prompt_accuracy[p])

    # Section 4: per-category metrics at the single best Part-1 temperature
    best_temp = max(TEMPERATURES, key=lambda t: temp_correct[t])
    predicted = {num: part1_results[num][best_temp][0] for num in article_nums}
    actual    = {num: get_correct_category(num)         for num in article_nums}

    metrics = {}
    for cat in CATEGORIES:
        tp = sum(1 for num in article_nums if predicted[num] == cat and actual[num] == cat)
        fp = sum(1 for num in article_nums if predicted[num] == cat and actual[num] != cat)
        fn = sum(1 for num in article_nums if predicted[num] != cat and actual[num] == cat)
        precision = (tp / (tp + fp) * 100) if (tp + fp) > 0 else 0.0
        recall    = (tp / (tp + fn) * 100) if (tp + fn) > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        metrics[cat] = {"precision": precision, "recall": recall, "f1": f1}

    avg_f1 = sum(metrics[cat]["f1"] for cat in CATEGORIES) / len(CATEGORIES)

    return {
        "article_nums":     article_nums,
        "n":                n,
        "per_article":      per_article,
        "temp_correct":     temp_correct,
        "total_correct":    total_correct,
        "total_possible":   n * 3,
        "mv_correct_count": mv_correct_count,
        "prompt_accuracy":  prompt_accuracy,
        "best_prompt":      best_prompt,
        "best_temp":        best_temp,
        "metrics":          metrics,
        "avg_f1":           avg_f1,
    }


def write_statistics(stats: dict, path: str) -> None:
    """Write Part 3 statistics to statistics.txt (4 sections: per-article, summary,
    prompt comparison, per-category precision/recall/F1)."""
    n = stats["n"]
    with open(path, "w", encoding="utf-8") as f:

        # Section 1: Per-article results from Part 1
        f.write("# Section 1: Per-Article Results\n")
        for num in stats["article_nums"]:
            pa = stats["per_article"][num]
            mv_str = "correct" if pa["majority_correct"] else "incorrect"
            f.write(f"{num}:\n")
            f.write(f"number correct: {pa['correct_count']}\n")
            f.write(f"majority voting: {mv_str}\n")

        # Section 2: Summary statistics from Part 1
        f.write("# Section 2: Summary Statistics\n")
        f.write("summary\n")
        for temp in TEMPERATURES:
            pct = stats["temp_correct"][temp] / n * 100
            f.write(f"percent correct temperature = {_fmt_temp(temp)}: {pct:.2f}\n")
        f.write(f"percent correct total: {stats['total_correct'] / stats['total_possible'] * 100:.2f}\n")
        f.write(f"percent correct majority voting: {stats['mv_correct_count'] / n * 100:.2f}\n")

        # Section 3: Prompt engineering comparison from Part 2
        f.write("# Section 3: Prompt Engineering Comparison\n")
        f.write("prompt comparison\n")
        for pname in PROMPTS:
            pct = stats["prompt_accuracy"][pname] / n * 100
            f.write(f"percent correct {pname} majority voting: {pct:.2f}\n")
        f.write(f"best prompt: {stats['best_prompt']}\n")

        # Section 4: Per-category metrics from best Part 1 temperature
        f.write("# Section 4: Per-Category Metrics\n")
        f.write(f"best configuration: {_fmt_temp(stats['best_temp'])}\n")
        for cat in CATEGORIES:
            m = stats["metrics"][cat]
            f.write(f"precision {cat}: {m['precision']:.2f}\n")
            f.write(f"recall {cat}: {m['recall']:.2f}\n")
            f.write(f"f1 {cat}: {m['f1']:.2f}\n")
        f.write(f"average f1: {stats['avg_f1']:.2f}\n")


# ─── Dataset loader ───────────────────────────────────────────────────────────

def load_articles(path: str = "articles.txt") -> list[tuple[int, str]]:
    """Parse articles.txt and return [(article_num, article_text), ...]."""
    articles = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            colon_idx = line.index(":")
            num  = int(line[:colon_idx].strip())
            text = line[colon_idx + 1:].strip()
            articles.append((num, text))
    return articles


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading articles from articles.txt ...")
    articles = load_articles("articles.txt")
    print(f"Loaded {len(articles)} articles.\n")

    print("=== Part 1: Classification at 3 temperatures ===")
    part1_results = run_part1(articles)
    write_classifications(part1_results, articles, "classifications.txt")
    print("classifications.txt written.\n")

    print("=== Part 2: Majority voting with 3 prompt techniques ===")
    part2_results = run_part2(articles)
    write_majority_voting(part2_results, articles, "majority_voting.txt")
    print("majority_voting.txt written.\n")

    print("=== Part 3: Statistics ===")
    stats = run_part3(articles, part1_results, part2_results)
    write_statistics(stats, "statistics.txt")
    print("statistics.txt written.\n")

    print("Done. All 3 output files generated.")
