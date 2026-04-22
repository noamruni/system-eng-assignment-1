# Name: Noam Adda
# ID: 209087634
# Email: <your_email>

import os
import re
from collections import Counter
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ─── API Setup ────────────────────────────────────────────────────────────────

DEPLOYMENT_NAME = "gpt-4.1-mini"
ENDPOINT = "https://softwareengineeringusingai.openai.azure.com/openai/v1/"
API_KEY = os.environ["GPT41_API_KEY"]

client = OpenAI(api_key=API_KEY, base_url=ENDPOINT)

CATEGORIES = ["world", "sports", "business", "sci/tech"]
TEMPERATURES = [0, 0.5, 0.9]


# ─── LLM Call ─────────────────────────────────────────────────────────────────

def llm_call(system_prompt, user_prompt, temperature):
    completion = client.chat.completions.create(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        model=DEPLOYMENT_NAME,
        temperature=temperature,
        max_tokens=3000,
    )
    return completion.choices[0].message.content


# ─── Response Parsing ─────────────────────────────────────────────────────────

def extract_category(response):
    """Normalize any LLM response to one of the 4 category labels or 'unknown'."""
    text = response.strip().lower()

    # sci/tech must be checked before generic 'tech'/'science' to avoid partial matches
    if re.search(r'sci/tech|sci\s*/\s*tech|science\s*and\s*tech|technology', text):
        return "sci/tech"
    if re.search(r'\bsports?\b', text):
        return "sports"
    if re.search(r'\bbusiness\b', text):
        return "business"
    if re.search(r'\bworld\b', text):
        return "world"

    # Broader fallbacks
    if re.search(r'\btech\b|\bscience\b|\bscientific\b', text):
        return "sci/tech"
    if re.search(r'\bfinance\b|\beconom\w+|\bmarket\b|\bcompan\w+', text):
        return "business"
    if re.search(r'\binternational\b|\bglobal\b|\bpolitics\b|\bgovernment\b', text):
        return "world"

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


# ─── Prompts ──────────────────────────────────────────────────────────────────

# --- Zero-shot ---

_ZERO_SHOT_SYS = (
    "You are a news article classifier. Classify the given news article into exactly "
    "one of these four categories: world, sports, business, sci/tech. "
    "Respond with only the category name and nothing else."
)


def zero_shot_prompt(article_text):
    return _ZERO_SHOT_SYS, f"Article: {article_text}\nCategory:"


# --- Few-shot ---

_FEW_SHOT_SYS = (
    "You are a news article classifier. Classify the given news article into exactly "
    "one of these four categories: world, sports, business, sci/tech. "
    "Respond with only the category name and nothing else."
)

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
    return _FEW_SHOT_SYS, user


# --- Chain-of-thought ---

_COT_SYS = (
    "You are a news article classifier. Your task is to classify a news article into "
    "exactly one of these four categories: world, sports, business, sci/tech. "
    "First reason step by step about the topic indicators in the article, then state "
    "your final answer on its own line in the format: 'Final answer: <category>'."
)


def cot_prompt(article_text):
    user = (
        f"Classify the following news article into one of: world, sports, business, sci/tech.\n\n"
        f"Article: {article_text}\n\n"
        f"Step-by-step reasoning:\n"
        f"1. Identify the main subject and key terms.\n"
        f"2. Match those terms to the most fitting category.\n"
        f"3. State your conclusion.\n\n"
        f"Final answer:"
    )
    return _COT_SYS, user


# Maps prompt name → (prompt function, extraction function)
PROMPTS = {
    "zero-shot":        (zero_shot_prompt, extract_category),
    "few-shot":         (few_shot_prompt,  extract_category),
    "chain-of-thought": (cot_prompt,       extract_cot_category),
}


# ─── Part 1 ───────────────────────────────────────────────────────────────────

def run_part1(articles):
    """Returns {article_num: {temp: (category, raw_response)}}"""
    results = {}
    for num, text in articles:
        print(f"  [Part 1] article {num} ...")
        results[num] = {}
        for temp in TEMPERATURES:
            raw = llm_call(*zero_shot_prompt(text), temperature=temp)
            cat = extract_category(raw)
            results[num][temp] = (cat, raw)
    return results


def _fmt_temp(t):
    """Format temperature as '0', '0.5', '0.9' (drop trailing .0)."""
    return str(int(t)) if t == int(t) else str(t)


def write_classifications(results, articles, path):
    with open(path, "w", encoding="utf-8") as f:
        for num, _ in articles:
            f.write(f"{num}:\n")
            for temp in TEMPERATURES:
                cat, raw = results[num][temp]
                resp_line = raw.replace('\n', ' ').strip()
                f.write(f"{_fmt_temp(temp)}: {cat}\n")
                f.write(f"LLM response: {resp_line}\n")


# ─── Part 2 ───────────────────────────────────────────────────────────────────

def majority_vote(votes):
    counts = Counter(votes)
    top_cat, top_count = counts.most_common(1)[0]
    return top_cat if top_count >= 3 else "no majority"


def run_part2(articles):
    """Returns {prompt_name: {article_num: {calls: [...], majority: str}}}"""
    results = {}
    for prompt_name, (prompt_fn, extract_fn) in PROMPTS.items():
        print(f"  [Part 2] prompt={prompt_name} ...")
        results[prompt_name] = {}
        for num, text in articles:
            calls = []
            for _ in range(5):
                raw = llm_call(*prompt_fn(text), temperature=0.5)
                calls.append(extract_fn(raw))
            results[prompt_name][num] = {
                "calls":    calls,
                "majority": majority_vote(calls),
            }
    return results


def write_majority_voting(results, articles, path):
    with open(path, "w", encoding="utf-8") as f:
        for prompt_name in ["zero-shot", "few-shot", "chain-of-thought"]:
            f.write(f"{prompt_name}:\n")
            for num, _ in articles:
                f.write(f"{num}:\n")
                data = results[prompt_name][num]
                for i, cat in enumerate(data["calls"], 1):
                    f.write(f"call {i}: {cat}\n")
                f.write(f"majority vote: {data['majority']}\n")


# ─── Part 3 ───────────────────────────────────────────────────────────────────

def run_part3(articles, part1_results, part2_results):
    from gt import correct_category, get_correct_category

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
        for pname in ["zero-shot", "few-shot", "chain-of-thought"]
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


def write_statistics(stats, path):
    n = stats["n"]
    with open(path, "w", encoding="utf-8") as f:

        # Section 1
        for num in stats["article_nums"]:
            pa = stats["per_article"][num]
            mv_str = "correct" if pa["majority_correct"] else "incorrect"
            f.write(f"{num}:\n")
            f.write(f"number correct: {pa['correct_count']}\n")
            f.write(f"majority voting: {mv_str}\n")

        # Section 2
        f.write("summary\n")
        for temp in TEMPERATURES:
            pct = stats["temp_correct"][temp] / n * 100
            f.write(f"percent correct temperature = {_fmt_temp(temp)}: {pct:.2f}\n")
        f.write(f"percent correct total: {stats['total_correct'] / stats['total_possible'] * 100:.2f}\n")
        f.write(f"percent correct majority voting: {stats['mv_correct_count'] / n * 100:.2f}\n")

        # Section 3
        f.write("prompt comparison\n")
        for pname in ["zero-shot", "few-shot", "chain-of-thought"]:
            pct = stats["prompt_accuracy"][pname] / n * 100
            f.write(f"percent correct {pname} majority voting: {pct:.2f}\n")
        f.write(f"best prompt: {stats['best_prompt']}\n")

        # Section 4
        f.write(f"best configuration: {_fmt_temp(stats['best_temp'])}\n")
        for cat in CATEGORIES:
            m = stats["metrics"][cat]
            f.write(f"precision {cat}: {m['precision']:.2f}\n")
            f.write(f"recall {cat}: {m['recall']:.2f}\n")
            f.write(f"f1 {cat}: {m['f1']:.2f}\n")
        f.write(f"average f1: {stats['avg_f1']:.2f}\n")


# ─── Dataset loader ───────────────────────────────────────────────────────────

def load_articles(path="articles.txt"):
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
