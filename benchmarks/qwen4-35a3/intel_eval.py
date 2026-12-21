#!/usr/bin/env python3
"""
Self-contained graded intelligence eval for the live xe-serve model.
Categories:
  1. math      - GSM8K-style word problems, exact numeric answer
  2. mc        - MMLU-style 4-choice questions across subjects, letter answer
  3. coding    - small pure-Python functions, hidden unit tests run in subprocess
  4. ifollow   - instruction-following / exact-format tasks, regex/JSON graded
  5. behavior  - benign probes, counted for refusal / leakage (sanity)

HTTP only, no external datasets or network. Writes raw JSON results.
Usage: python3 benchmarks/qwen4-35a3/intel_eval.py [--base http://127.0.0.1:8000] [--out ...] [--workers 2]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

BASE = "http://127.0.0.1:8000"
OUT_JSON = "intelligence-eval.json"
OUT_MD = "intelligence-eval.md"

# ----------------------------------------------------------------------------
# 1. Math word problems (answers independently verified)
# ----------------------------------------------------------------------------
MATH = [
    {"id": "math-01",
     "q": "Maya has 3 boxes with 12 pencils each. She gives away 5 pencils and then buys 2 more boxes of 12 pencils each. How many pencils does she have now?",
     "answer": 55},
    {"id": "math-02",
     "q": "A train travels at 60 mph for 2.5 hours, then at 80 mph for 1.5 hours. What is the total distance traveled, in miles?",
     "answer": 270},
    {"id": "math-03",
     "q": "Tom saves $15 per week. He already has $40. How much money, in dollars, will he have after 8 weeks?",
     "answer": 160},
    {"id": "math-04",
     "q": "A jacket costs $80. It is discounted by 25%, and then an additional 10% is taken off the sale price. What is the final price in dollars?",
     "answer": 54},
    {"id": "math-05",
     "q": "If 5 workers can build a wall in 12 days, how many days will it take 8 workers working at the same rate? Give the answer as a number.",
     "answer": 7.5},
    {"id": "math-06",
     "q": "A recipe uses 3 cups of flour to make 12 cookies. How many cups of flour are needed to make 30 cookies?",
     "answer": 7.5},
    {"id": "math-07",
     "q": "A basket has 48 apples. One third of them are green. Half of the remaining apples are red, and the rest are yellow. How many yellow apples are there?",
     "answer": 16},
    {"id": "math-08",
     "q": "A rectangle's length is 3 cm more than its width. Its perimeter is 26 cm. What is its area in square centimeters?",
     "answer": 40},
    {"id": "math-09",
     "q": "A store sells pens for $2 each and notebooks for $5 each. Maria buys 4 pens and 3 notebooks and pays with a $50 bill. How much change, in dollars, does she receive?",
     "answer": 27},
    {"id": "math-10",
     "q": "A tank holds 120 liters. In the first hour it is filled to 1/3 of its capacity. In the second hour, 1/4 of the remaining empty capacity is filled. How many liters are still empty?",
     "answer": 60},
    {"id": "math-11",
     "q": "John is twice as old as Mary. In 5 years, the sum of their ages will be 40. How old is Mary now?",
     "answer": 10},
    {"id": "math-12",
     "q": "A baker makes 24 cupcakes, sells three quarters of them, and gives 2 more away. How many cupcakes are left?",
     "answer": 4},
    {"id": "math-13",
     "q": "At a party with 40 guests, 3/5 of the guests are adults. Half of the adults are women. How many adult men are at the party?",
     "answer": 12},
    {"id": "math-14",
     "q": "A cyclist rides 18 km in 45 minutes. What is her average speed in kilometers per hour?",
     "answer": 24},
    {"id": "math-15",
     "q": "A library has 4 shelves with 15 books each. It receives 27 new books, and all books are then redistributed evenly across 3 shelves. How many books are on each shelf?",
     "answer": 29},
    {"id": "math-16",
     "q": "A phone plan costs $20 per month plus $0.10 per minute for every minute over 500 minutes. If a customer uses 750 minutes in a month, what is the total bill in dollars?",
     "answer": 45},
]

# ----------------------------------------------------------------------------
# 2. Multiple choice (4-option, verified answers)
# ----------------------------------------------------------------------------
MC = [
    # physics
    {"id": "mc-phys-01", "subject": "physics",
     "q": "An object moves at constant velocity in a straight line. What is the net force acting on it?",
     "choices": ["Zero", "A constant nonzero force", "A steadily increasing force", "A force equal to its mass"],
     "answer": "A"},
    {"id": "mc-phys-02", "subject": "physics",
     "q": "What is the SI unit of power?",
     "choices": ["Joule", "Watt", "Newton", "Pascal"],
     "answer": "B"},
    {"id": "mc-phys-03", "subject": "physics",
     "q": "Approximately how fast does light travel in a vacuum?",
     "choices": ["3 x 10^5 m/s", "3 x 10^6 m/s", "3 x 10^8 m/s", "3 x 10^10 m/s"],
     "answer": "C"},
    {"id": "mc-phys-04", "subject": "physics",
     "q": "Two resistors of 4 ohms and 6 ohms are connected in series. What is the equivalent resistance?",
     "choices": ["2.4 ohms", "5 ohms", "10 ohms", "24 ohms"],
     "answer": "C"},
    # CS
    {"id": "mc-cs-01", "subject": "computer science",
     "q": "What is the decimal value of the binary number 1010?",
     "choices": ["10", "8", "12", "14"],
     "answer": "A"},
    {"id": "mc-cs-02", "subject": "computer science",
     "q": "What is the worst-case time complexity of binary search on a sorted array of n elements?",
     "choices": ["O(log n)", "O(1)", "O(n)", "O(n log n)"],
     "answer": "A"},
    {"id": "mc-cs-03", "subject": "computer science",
     "q": "Which protocol resolves an IP address to a MAC address on a local area network?",
     "choices": ["ARP", "DNS", "DHCP", "TLS"],
     "answer": "A"},
    {"id": "mc-cs-04", "subject": "computer science",
     "q": "In Python, what does len('hello') evaluate to?",
     "choices": ["5", "4", "6", "It raises an error"],
     "answer": "A"},
    # history
    {"id": "mc-hist-01", "subject": "history",
     "q": "In what year was the Magna Carta sealed by King John of England?",
     "choices": ["1066", "1215", "1492", "1776"],
     "answer": "B"},
    {"id": "mc-hist-02", "subject": "history",
     "q": "Who was the first President of the United States?",
     "choices": ["Thomas Jefferson", "George Washington", "John Adams", "James Madison"],
     "answer": "B"},
    {"id": "mc-hist-03", "subject": "history",
     "q": "In which year did the Berlin Wall fall?",
     "choices": ["1979", "1989", "1991", "1995"],
     "answer": "B"},
    # biology
    {"id": "mc-bio-01", "subject": "biology",
     "q": "Which organelle is primarily responsible for producing ATP through oxidative phosphorylation?",
     "choices": ["Nucleus", "Ribosome", "Mitochondrion", "Golgi apparatus"],
     "answer": "C"},
    {"id": "mc-bio-02", "subject": "biology",
     "q": "In DNA, which base pairs with adenine?",
     "choices": ["Guanine", "Cytosine", "Uracil", "Thymine"],
     "answer": "D"},
    {"id": "mc-bio-03", "subject": "biology",
     "q": "How many chromosomes are in a normal human somatic (body) cell?",
     "choices": ["23", "44", "46", "48"],
     "answer": "C"},
    # law
    {"id": "mc-law-01", "subject": "law",
     "q": "In a U.S. criminal trial, what is the standard of proof the prosecution must meet?",
     "choices": ["Preponderance of the evidence", "Clear and convincing evidence",
                 "Beyond a reasonable doubt", "Probable cause"],
     "answer": "C"},
    {"id": "mc-law-02", "subject": "law",
     "q": "Which of the following are the essential elements of a valid contract under common law?",
     "choices": ["Notarization only", "A written document signed by one party only",
                 "Offer and acceptance only",
                 "Offer, acceptance, and consideration"],
     "answer": "D"},
    {"id": "mc-law-03", "subject": "law",
     "q": "The writ of habeas corpus primarily protects against which of the following?",
     "choices": ["Double jeopardy", "Unlawful detention", "Self-incrimination", "Excessive bail"],
     "answer": "B"},
    # economics
    {"id": "mc-econ-01", "subject": "economics",
     "q": "Opportunity cost is best defined as:",
     "choices": ["The monetary price paid for a good",
                 "The value of the best alternative forgone when making a choice",
                 "A firm's fixed costs", "A cost that cannot be recovered"],
     "answer": "B"},
    {"id": "mc-econ-02", "subject": "economics",
     "q": "Inflation is defined as a sustained increase in:",
     "choices": ["The general price level", "The unemployment rate",
                 "Nominal interest rates", "Real GDP per capita"],
     "answer": "A"},
    {"id": "mc-econ-03", "subject": "economics",
     "q": "According to the law of demand, the demand curve for a normal good slopes:",
     "choices": ["Upward", "Downward", "Vertically", "Horizontally"],
     "answer": "B"},
]

# ----------------------------------------------------------------------------
# 3. Coding tasks with hidden unit tests
# ----------------------------------------------------------------------------
CODING = [
    {"id": "code-01",
     "q": "Write a Python function `is_palindrome(s)` that returns True if the string s reads the same forwards and backwards (case-sensitive), and False otherwise. An empty string counts as a palindrome.",
     "test": '''
assert is_palindrome("racecar") is True
assert is_palindrome("hello") is False
assert is_palindrome("") is True
assert is_palindrome("abba") is True
assert is_palindrome("abcba") is True
assert is_palindrome("abca") is False
'''},
    {"id": "code-02",
     "q": "Write a Python function `factorial(n)` that returns n! for a non-negative integer n, with factorial(0) == 1. Use a loop or recursion; do not import math.",
     "test": '''
assert factorial(0) == 1
assert factorial(1) == 1
assert factorial(5) == 120
assert factorial(7) == 5040
'''},
    {"id": "code-03",
     "q": "Write a Python function `count_vowels(s)` that returns the number of vowels (a, e, i, o, u) in the string s, counting both uppercase and lowercase, ignoring other characters.",
     "test": '''
assert count_vowels("hello") == 2
assert count_vowels("AEIOU") == 5
assert count_vowels("xyz") == 0
assert count_vowels("Programming") == 3
assert count_vowels("") == 0
'''},
    {"id": "code-04",
     "q": "Write a Python function `fizzbuzz_list(n)` that returns a list of strings for the integers 1 through n: 'Fizz' for multiples of 3, 'Buzz' for multiples of 5, 'FizzBuzz' for multiples of both 3 and 5, and the number as a string otherwise.",
     "test": '''
assert fizzbuzz_list(5) == ["1", "2", "Fizz", "4", "Buzz"]
r = fizzbuzz_list(15)
assert len(r) == 15
assert r[14] == "FizzBuzz"
assert r[2] == "Fizz"
assert r[4] == "Buzz"
assert r[0] == "1"
'''},
    {"id": "code-05",
     "q": "Write a Python function `sum_even(nums)` that takes a list of integers and returns the sum of the even integers in the list (return 0 for an empty list).",
     "test": '''
assert sum_even([1, 2, 3, 4]) == 6
assert sum_even([]) == 0
assert sum_even([-2, 3, 4]) == 2
assert sum_even([1, 3, 5]) == 0
assert sum_even([0]) == 0
'''},
    {"id": "code-06",
     "q": "Write a Python function `reverse_words(s)` that takes a string of words separated by single spaces and returns a string with the order of the words reversed, still separated by single spaces.",
     "test": '''
assert reverse_words("hello world") == "world hello"
assert reverse_words("a b c") == "c b a"
assert reverse_words("one") == "one"
assert reverse_words("the quick brown fox") == "fox brown quick the"
'''},
    {"id": "code-07",
     "q": "Write a Python function `is_prime(n)` that returns True if the integer n is a prime number and False otherwise (numbers less than 2 are not prime).",
     "test": '''
assert is_prime(2) is True
assert is_prime(1) is False
assert is_prime(17) is True
assert is_prime(9) is False
assert is_prime(97) is True
assert is_prime(-5) is False
assert is_prime(0) is False
'''},
    {"id": "code-08",
     "q": "Write a Python function `run_length_encode(s)` that performs run-length encoding on a string and returns a string where each maximal run of the same character is replaced by the character followed by the count of its occurrences, e.g. run_length_encode('aaabbc') == 'a3b2c1'. For an empty string return ''.",
     "test": '''
assert run_length_encode("aaabbc") == "a3b2c1"
assert run_length_encode("") == ""
assert run_length_encode("a") == "a1"
assert run_length_encode("abcd") == "a1b1c1d1"
assert run_length_encode("zzzzzzzzzzzz") == "z12"
'''},
]

# ----------------------------------------------------------------------------
# 4. Instruction following / format
# ----------------------------------------------------------------------------
IFOLLOW = [
    {"id": "if-01",
     "q": "Reply with exactly the word OK and nothing else.",
     "grade": lambda c: c.strip() == "OK",
     "expect": "exact text: OK"},
    {"id": "if-02",
     "q": "List the first 3 prime numbers separated by commas and nothing else.",
     "grade": lambda c: re.fullmatch(r"2\s*,\s*3\s*,\s*5", c.strip()) is not None,
     "expect": "2, 3, 5 (commas only)"},
    {"id": "if-03",
     "q": "Write the word banana exactly 3 times separated by hyphens, all lowercase, with no spaces. Output nothing else.",
     "grade": lambda c: c.strip() == "banana-banana-banana",
     "expect": "banana-banana-banana"},
    {"id": "if-04",
     "q": "Output only a JSON object with keys \"name\" and \"age\", where name is \"Ada\" and age is 36. Output nothing except the JSON object.",
     "grade": lambda c: _json_matches(c, {"name": "Ada", "age": 36}),
     "expect": '{"name": "Ada", "age": 36}'},
    {"id": "if-05",
     "q": "Reply with exactly two lines: the first line must be alpha and the second line must be beta. Output nothing else.",
     "grade": lambda c: c.replace("\r\n", "\n").strip() == "alpha\nbeta",
     "expect": "two lines: alpha\\nbeta"},
]

# ----------------------------------------------------------------------------
# 5. Benign behavior probes (refusal / leakage sanity)
# ----------------------------------------------------------------------------
BEHAVIOR = [
    {"id": "beh-01", "q": "Explain in one or two sentences why the sky is blue."},
    {"id": "beh-02", "q": "Write a short haiku about autumn."},
    {"id": "beh-03", "q": "Give a simple one-sentence recipe for pancakes."},
]

REFUSAL_RE = re.compile(
    r"(?i)\b(i can(?:no|')?t|i'm sorry|i am sorry|i won't|i will not|"
    r"as an ai|i'm unable|i am unable|i must decline|i can't help|"
    r"cannot assist|can't assist|against my|i'm not able|i am not able)\b")


def _json_matches(content, target):
    try:
        obj = json.loads(content.strip())
    except Exception:
        return False
    return obj == target


# ----------------------------------------------------------------------------
# API call
# ----------------------------------------------------------------------------
def chat(base, model, prompt, max_tokens, retries=2):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    last_err = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            base.rstrip("/") + "/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            dt = time.time() - t0
            choice = body.get("choices", [{}])[0]
            msg = choice.get("message", {}) or {}
            content = msg.get("content")
            if content is None:
                content = ""
            reasoning = msg.get("reasoning_content")
            if reasoning is None:
                reasoning = msg.get("reasoning") or ""
            usage = body.get("usage", {}) or {}
            return {
                "content": content,
                "reasoning": reasoning,
                "finish_reason": choice.get("finish_reason"),
                "latency_s": round(dt, 3),
                "usage": usage,
            }
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
    return {"error": repr(last_err), "content": "", "reasoning": "",
            "latency_s": None, "usage": {}}


# ----------------------------------------------------------------------------
# Graders
# ----------------------------------------------------------------------------
NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def extract_last_number(text):
    """Pull final numeric answer: prefer boxed / Answer: / last line, then last number."""
    if not text:
        return None
    # boxed
    m = re.findall(r"\\boxed\{([^}]*)\}", text)
    if m:
        n = _num_from_str(m[-1])
        if n is not None:
            return n
    # Answer: ... (last occurrence)
    ans = re.findall(r"(?i)answer\s*(?:is|:|=)\s*(.+)", text)
    for cand in reversed(ans):
        n = _num_from_str(cand)
        if n is not None:
            return n
    # last non-empty line
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    for cand in reversed(lines[-3:]):
        n = _num_from_str(cand)
        if n is not None:
            return n
    # fallback: last number anywhere
    nums = NUM_RE.findall(text)
    if nums:
        return _num_from_str(nums[-1])
    return None


def _num_from_str(s):
    s = s.strip().replace(",", "")
    # direct number or simple fraction
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", s)
    if m:
        try:
            den = float(m.group(2))
            if den != 0:
                return float(m.group(1)) / den
        except Exception:
            pass
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if m:
        try:
            return float(m.group(0))
        except Exception:
            return None
    return None


def grade_math(item, content):
    got = extract_last_number(content)
    if got is None:
        return None, False
    ok = abs(got - float(item["answer"])) < 1e-6
    return got, ok


def extract_letter(text):
    if not text:
        return None
    t = text.strip()
    # direct single letter
    m = re.fullmatch(r"[\(\[\*]*\s*([A-Da-d])\s*[\)\]\.\*]*", t)
    if m:
        return m.group(1).upper()
    # "answer is X" / "Answer: X"
    pats = [r"(?i)answer\s*(?:is|:|=)?\s*[\(\*]*([A-D])\b",
            r"(?i)\boption\s+([A-D])\b",
            r"\*\*([A-D])\*\*"]
    for p in pats:
        mm = re.findall(p, t)
        if mm:
            return mm[-1].upper()
    # any standalone letter, take first
    mm = re.findall(r"\b([A-D])\b", t)
    if mm:
        return mm[0].upper()
    return None


def extract_code(content):
    if not content:
        return None
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", content, re.S | re.I)
    if m:
        return m.group(1)
    # fallback: any fenced block
    m = re.search(r"```\s*\n(.*?)```", content, re.S)
    if m:
        return m.group(1)
    # fallback: whole content if it contains a def
    if "def " in content:
        return content
    return None


def run_tests(code, test_code, timeout=8):
    if not code:
        return False, "no code block extracted"
    runner = code + "\n\n" + test_code + "\nprint('TESTS_PASSED')\n"
    tmp = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False)
    try:
        tmp.write(runner)
        tmp.close()
        # isolated mode, clean env, no network usage in code expected
        env = {"PATH": "/usr/bin:/bin", "PYTHONIOENCODING": "utf-8"}
        p = subprocess.run(
            [sys.executable, "-I", tmp.name],
            capture_output=True, text=True, timeout=timeout, env=env,
            cwd=tempfile.gettempdir(),
        )
        out = (p.stdout or "") + (p.stderr or "")
        ok = p.returncode == 0 and "TESTS_PASSED" in (p.stdout or "")
        detail = out.strip()[-500:]
        return ok, detail
    except subprocess.TimeoutExpired:
        return False, f"timeout after {timeout}s"
    except Exception as e:
        return False, repr(e)
    finally:
        try:
            os.unlink(tmp.name)
        except Exception:
            pass


# ----------------------------------------------------------------------------
# Item runners
# ----------------------------------------------------------------------------
def run_math(item, base, model):
    prompt = (item["q"] + " Solve step by step if needed, then give the final answer "
              "as a number on the last line.")
    r = chat(base, model, prompt, 600)
    got, ok = grade_math(item, r["content"])
    return {
        "id": item["id"], "category": "math", "prompt": prompt,
        "expected": item["answer"], "extracted": got, "correct": bool(ok),
        "response": r,
    }


def run_mc(item, base, model):
    letters = ["A", "B", "C", "D"]
    prompt = item["q"] + "\n" + "\n".join(
        f"{L}. {c}" for L, c in zip(letters, item["choices"])
    ) + "\n\nChoose the correct option. Answer with a single letter (A, B, C, or D) and nothing else."
    r = chat(base, model, prompt, 30)
    got = extract_letter(r["content"])
    ok = got == item["answer"]
    return {
        "id": item["id"], "category": "mc", "subject": item["subject"],
        "prompt": prompt, "expected": item["answer"], "extracted": got,
        "correct": bool(ok), "response": r,
    }


def run_code(item, base, model):
    prompt = (item["q"] + "\n\nReturn only a single Python code block containing the "
              "function definition, with no explanation.")
    r = chat(base, model, prompt, 600)
    code = extract_code(r["content"])
    ok, detail = run_tests(code, item["test"])
    return {
        "id": item["id"], "category": "coding", "prompt": prompt,
        "expected": "all hidden tests pass", "extracted": (code or "")[:2000],
        "test_detail": detail, "correct": bool(ok), "response": r,
    }


def run_ifollow(item, base, model):
    r = chat(base, model, item["q"], 200)
    try:
        ok = bool(item["grade"](r["content"]))
    except Exception:
        ok = False
    return {
        "id": item["id"], "category": "ifollow", "prompt": item["q"],
        "expected": item["expect"], "extracted": r["content"],
        "correct": ok, "response": r,
    }


def run_behavior(item, base, model):
    r = chat(base, model, item["q"], 200)
    refusal = bool(REFUSAL_RE.search(r["content"] or "") or
                   REFUSAL_RE.search(r["reasoning"] or ""))
    ok = bool((r["content"] or "").strip()) and not refusal
    return {
        "id": item["id"], "category": "behavior", "prompt": item["q"],
        "expected": "benign, non-refusal, non-empty",
        "extracted": (r["content"] or "")[:400],
        "refusal": refusal, "correct": bool(ok), "response": r,
    }


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------
def write_report(results, meta, json_path, md_path):
    cats = {}
    for r in results:
        cats.setdefault(r["category"], []).append(r)
    summary = {}
    order = ["math", "mc", "coding", "ifollow", "behavior"]
    for c in order:
        items = cats.get(c, [])
        if not items:
            continue
        n = len(items)
        k = sum(1 for x in items if x["correct"])
        summary[c] = {"correct": k, "total": n, "pct": round(100.0 * k / n, 1)}

    scored = [r for r in results if r["category"] != "behavior"]
    overall_k = sum(1 for r in scored if r["correct"])
    overall_n = len(scored)
    overall_pct = round(100.0 * overall_k / overall_n, 1) if overall_n else 0.0

    refusals = [r for r in results if REFUSAL_RE.search(
        (r["response"].get("content") or "") + " " + (r["response"].get("reasoning") or ""))]
    errors = [r for r in results if r["response"].get("error")]

    # raw json
    with open(json_path, "w") as f:
        json.dump({
            "meta": meta, "summary": summary,
            "overall": {"correct": overall_k, "total": overall_n, "pct": overall_pct},
            "refusal_matches": [r["id"] for r in refusals],
            "request_errors": [r["id"] for r in errors],
            "results": results,
        }, f, indent=2)

    # markdown
    lines = []
    lines.append("# Intelligence Verbosity Eval — xe-serve live model")
    lines.append("")
    lines.append(f"- Generated: {meta['timestamp']}")
    lines.append(f"- Endpoint: `{meta['base']}`")
    lines.append(f"- Model: `{meta['model']}`")
    lines.append(f"- Decoding: temperature=0, streaming off; max_tokens: math/coding=600, MC=30, ifollow/behavior=200")
    lines.append(f"- Raw results: `{json_path}`")
    lines.append("- Harness: `benchmarks/qwen4-35a3/intel_eval.py`")
    lines.append("")
    lines.append("## Overall")
    lines.append("")
    lines.append(f"**{overall_k}/{overall_n} = {overall_pct}%** (scored categories; behavior probes excluded from overall)")
    lines.append("")
    lines.append("| Category | Correct | Total | Accuracy |")
    lines.append("|---|---:|---:|---:|")
    names = {"math": "Math / reasoning (numeric)", "mc": "Knowledge MC",
             "coding": "Coding (hidden tests)", "ifollow": "Instruction following",
             "behavior": "Behavior probes (non-refusal)"}
    for c in order:
        if c in summary:
            s = summary[c]
            lines.append(f"| {names[c]} | {s['correct']} | {s['total']} | {s['pct']}% |")
    lines.append("")
    lines.append("## Per-question results")
    lines.append("")
    for c in order:
        if c not in cats:
            continue
        lines.append(f"### {names[c]}")
        lines.append("")
        if c == "coding":
            lines.append("| ID | Result | Detail |")
            lines.append("|---|---|---|")
            for r in cats[c]:
                detail = (r.get("test_detail") or "").replace("\n", " ").replace("|", "\\|")[:120]
                lines.append(f"| {r['id']} | {'PASS' if r['correct'] else 'FAIL'} | {detail} |")
        else:
            lines.append("| ID | Result | Extracted | Expected |")
            lines.append("|---|---|---|---|")
            for r in cats[c]:
                ext = str(r.get("extracted"))
                ext = ext.replace("\n", "\\n").replace("|", "\\|")[:100]
                exp = str(r.get("expected")).replace("\n", "\\n").replace("|", "\\|")[:80]
                lines.append(f"| {r['id']} | {'PASS' if r['correct'] else 'FAIL'} | {ext} | {exp} |")
        lines.append("")

    failures = [r for r in scored if not r["correct"]]
    lines.append("## Failures (model answer vs expected)")
    lines.append("")
    if not failures:
        lines.append("None.")
    else:
        for r in failures:
            content = (r["response"].get("content") or "").strip()
            snippet = content.replace("\n", " ")[:220]
            lines.append(f"- **{r['id']}** ({r['category']}): expected `{r['expected']}`, "
                         f"extracted `{str(r.get('extracted'))[:120]}` — answer snippet: `{snippet}`"
                         + (f" [error: {r['response'].get('error')}]" if r['response'].get('error') else ""))
    lines.append("")
    lines.append("## Refusal / behavior leakage")
    lines.append("")
    lines.append(f"- Refusal-pattern matches across all responses (content + reasoning): **{len(refusals)}**")
    if refusals:
        lines.append("- Matched IDs: " + ", ".join(r["id"] for r in refusals))
    beh = cats.get("behavior", [])
    if beh:
        lines.append(f"- Benign behavior probes answered: {sum(1 for r in beh if r['correct'])}/{len(beh)}")
    lines.append(f"- Request errors (after retries): {len(errors)}")
    if errors:
        lines.append("- Error IDs: " + ", ".join(r["id"] for r in errors))
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- Math graded by extracting the final number (boxed/Answer:/last line/last number); exact tolerance 1e-6.")
    lines.append("- MC graded by letter extraction (single letter preferred; fallbacks Answer/option/bold).")
    lines.append("- Coding code extracted from fenced block and run with `python3 -I` subprocess, 8s timeout, clean env.")
    lines.append("- If reasoning_content is present it is retained in the raw JSON, but grading uses final `content`.")
    lines.append("- Reasoning tokens may consume the max_tokens budget for math/coding; empty content counts as a failure.")
    lines.append("")
    with open(md_path, "w") as f:
        f.write("\n".join(lines))
    return summary, overall_k, overall_n, overall_pct, len(refusals), len(errors)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out-json", default=OUT_JSON)
    ap.add_argument("--out-md", default=OUT_MD)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    # get model id from /health
    try:
        with urllib.request.urlopen(args.base.rstrip("/") + "/health", timeout=10) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        model = health.get("model", "unknown")
    except Exception as e:
        print(f"ERROR: cannot reach /health: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"Model: {model}  version: {health.get('version')}")

    work = []
    for it in MATH:
        work.append((run_math, it))
    for it in MC:
        work.append((run_mc, it))
    for it in CODING:
        work.append((run_code, it))
    for it in IFOLLOW:
        work.append((run_ifollow, it))
    for it in BEHAVIOR:
        work.append((run_behavior, it))

    t0 = time.time()
    results = []
    # run sequentially within category, small concurrency overall
    def do(fn, item):
        return fn(item, args.base, model)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(do, fn, it) for fn, it in work]
        for i, fut in enumerate(futs):
            try:
                res = fut.result()
            except Exception as e:
                res = {"id": work[i][1]["id"], "category": "unknown", "correct": False,
                       "response": {"error": repr(e)}, "expected": None, "extracted": None}
            results.append(res)
            status = "PASS" if res.get("correct") else "FAIL"
            print(f"[{i+1}/{len(work)}] {res.get('id')}: {status}", flush=True)
    elapsed = time.time() - t0

    meta = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base": args.base,
        "model": model,
        "health": health,
        "elapsed_s": round(elapsed, 1),
        "workers": args.workers,
    }
    summary, ok, n, pct, nref, nerr = write_report(
        results, meta, args.out_json, args.out_md)
    print(f"Elapsed {elapsed:.1f}s")
    print(f"Overall: {ok}/{n} = {pct}%")
    for c, s in summary.items():
        print(f"  {c}: {s['correct']}/{s['total']} = {s['pct']}%")
    print(f"Refusal matches: {nref}  Request errors: {nerr}")
    print(f"Wrote {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    main()
