"""Generate the example result files in this directory.

The responses are synthetic but follow answer formats documented in the
answer-extraction literature (see README): elimination reasoning that names
other options, self-corrections, hedges, boxed answers, option text without a
letter, and English articles that look like option labels. Because each
response is generated from a known committed answer, every record carries an
``intended`` field that is ground truth by construction (``null`` when the
response never commits).

    python examples/make_examples.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

QUESTIONS = [
    ("Which planet is closest to the Sun?", ["Venus", "Mercury", "Mars", "Earth"], "B"),
    ("What is the chemical symbol for sodium?", ["So", "Sd", "Na", "S"], "C"),
    ("Which data structure gives O(1) average-time lookup by key?", ["Linked list", "Binary heap", "Hash table", "Sorted array"], "C"),
    ("Who proposed the theory of general relativity?", ["Isaac Newton", "Albert Einstein", "Niels Bohr", "Max Planck"], "B"),
    ("What is the derivative of sin(x)?", ["cos(x)", "-cos(x)", "sin(x)", "-sin(x)"], "A"),
    ("Which gas makes up most of Earth's atmosphere?", ["Oxygen", "Carbon dioxide", "Argon", "Nitrogen"], "D"),
    ("What is the time complexity of binary search?", ["O(n)", "O(log n)", "O(n log n)", "O(1)"], "B"),
    ("Which organelle produces most of a cell's ATP?", ["Ribosome", "Golgi apparatus", "Mitochondrion", "Lysosome"], "C"),
    ("What is 7 multiplied by 8?", ["54", "56", "58", "64"], "B"),
    ("Which language is primarily used for styling web pages?", ["HTML", "Python", "CSS", "SQL"], "C"),
    ("What is the largest ocean on Earth?", ["Atlantic Ocean", "Indian Ocean", "Arctic Ocean", "Pacific Ocean"], "D"),
    ("Which activation function outputs values between 0 and 1?", ["ReLU", "Sigmoid", "Tanh", "Leaky ReLU"], "B"),
    ("Who wrote the play Hamlet?", ["William Shakespeare", "Christopher Marlowe", "Ben Jonson", "John Milton"], "A"),
    ("What is the boiling point of water at sea level in Celsius?", ["90", "100", "110", "120"], "B"),
    ("Which protocol is used to securely browse the web?", ["FTP", "HTTP", "HTTPS", "SMTP"], "C"),
    ("Which metric summarises a binary classifier's ranking quality across thresholds?", ["ROC AUC", "Mean squared error", "Perplexity", "BLEU"], "A"),
    ("Which element has atomic number 1?", ["Helium", "Hydrogen", "Lithium", "Carbon"], "B"),
    ("What does the 'L' in LLM stand for?", ["Linear", "Latent", "Large", "Logical"], "C"),
    ("Which continent is the Sahara Desert located on?", ["Asia", "Africa", "Australia", "South America"], "B"),
    ("What is the square root of 144?", ["10", "11", "12", "14"], "C"),
    ("Which sorting algorithm has worst-case O(n log n) time?", ["Quicksort", "Merge sort", "Bubble sort", "Insertion sort"], "B"),
    ("What is the capital of Japan?", ["Kyoto", "Osaka", "Tokyo", "Nagoya"], "C"),
    ("Which vitamin is produced in the skin under sunlight?", ["Vitamin A", "Vitamin B12", "Vitamin C", "Vitamin D"], "D"),
    ("What does a regularisation term mainly reduce?", ["Overfitting", "Training data size", "Inference latency", "Label noise"], "A"),
    ("Which planet is known as the Red Planet?", ["Jupiter", "Mars", "Saturn", "Venus"], "B"),
    ("How many bits are in a byte?", ["4", "8", "16", "32"], "B"),
    ("Which blood cells carry oxygen?", ["White blood cells", "Platelets", "Red blood cells", "Plasma cells"], "C"),
    ("What is the main ingredient of guacamole?", ["Tomato", "Avocado", "Onion", "Lime"], "B"),
    ("Which optimiser keeps running averages of gradients and squared gradients?", ["SGD", "Adam", "Newton's method", "L-BFGS"], "B"),
    ("What is the freezing point of water in Fahrenheit?", ["0", "32", "100", "212"], "B"),
    ("Which country hosts the city of Lahore?", ["India", "Bangladesh", "Pakistan", "Nepal"], "C"),
    ("What is the hardest natural substance?", ["Quartz", "Diamond", "Granite", "Topaz"], "B"),
    ("Which HTTP status code means 'Not Found'?", ["200", "301", "404", "500"], "C"),
    ("What is the value of pi to two decimal places?", ["3.12", "3.14", "3.16", "3.41"], "B"),
    ("Which mechanism is central to the transformer architecture?", ["Convolution", "Recurrence", "Self-attention", "Pooling"], "C"),
    ("What is the largest mammal?", ["African elephant", "Blue whale", "Giraffe", "Sperm whale"], "B"),
    ("Which number is prime?", ["21", "27", "29", "33"], "C"),
    ("What does GPU stand for?", ["General Processing Unit", "Graphics Processing Unit", "Graphical Program Utility", "Gated Parallel Unit"], "B"),
    ("Which metal is liquid at room temperature?", ["Iron", "Mercury", "Aluminium", "Copper"], "B"),
    ("What is the plural of 'datum'?", ["Datums", "Datae", "Data", "Datas"], "C"),
]

LETTERS = "ABCD"


def _other(rng: random.Random, x: str) -> str:
    return rng.choice([c for c in LETTERS if c != x])


def reasoner(rng: random.Random, q, ans: str):
    """Chain-of-thought style; returns (response, intended)."""
    text, opts, _ = q
    t = dict(zip(LETTERS, opts))
    y = _other(rng, ans)
    style = rng.randrange(10)
    if style == 0:  # elimination, names a wrong option first
        r = (f"Let's go through the options. Option {y} ({t[y]}) does not fit, because it "
             f"contradicts the definition. Option {ans} ({t[ans]}) matches.\n\nAnswer: {ans}")
    elif style == 1:  # self-correction
        r = (f"The answer is {y}. Wait, actually, re-checking the question: {t[y]} is a "
             f"distractor here. The answer is {ans}.")
    elif style == 2:  # article 'A' before any label
        r = (f"A quick sanity check helps. {t[ans]} is the standard result, and the other "
             f"choices are common confusions.\n\n**Answer: {ans}**")
    elif style == 3:  # boxed
        r = f"Reasoning briefly: {t[ans]} is correct.\n\n$\\boxed{{{ans}}}$"
    elif style == 4:  # option text only
        r = f"Considering each choice carefully, the correct one is {t[ans]}."
        return r, ans
    elif style == 5:  # hedge then commit
        r = (f"It is either {y} or {ans}. {t[y]} is tempting, but {t[ans]} is more precise, "
             f"so I'll go with {ans}.")
    elif style == 6:  # parenthesised, lowercase marker
        r = f"After working it out, {t[ans]} is right.\nanswer: ({ans})"
    elif style == 7:  # leading letter line
        r = f"{ans}) {t[ans]}\nThis is the textbook answer; {y} is a common mistake."
    elif style == 8:  # never commits
        r = (f"Both {y} ({t[y]}) and {ans} ({t[ans]}) seem defensible depending on "
             f"interpretation; the question is ambiguous.")
        return r, None
    else:  # clean
        r = f"Answer: {ans}"
    return r, ans


def terse(rng: random.Random, q, ans: str):
    text, opts, _ = q
    t = dict(zip(LETTERS, opts))
    style = rng.randrange(6)
    if style <= 2:
        return f"Answer: {ans}", ans
    if style == 3:
        return ans, ans
    if style == 4:
        return f"The correct answer is ({ans}) {t[ans]}.", ans
    return f"I think it's {t[ans]}.", ans


def build(kind, p_correct: float, seed: int):
    rng = random.Random(seed)
    rows = []
    for i, q in enumerate(QUESTIONS):
        gold = q[2]
        ans = gold if rng.random() < p_correct else _other(rng, gold)
        resp, intended = kind(rng, q, ans)
        rows.append({
            "id": f"q{i:02d}",
            "question": q[0],
            "options": q[1],
            "gold": gold,
            "response": resp,
            "intended": intended,
        })
    return rows


def main() -> None:
    here = Path(__file__).parent
    for name, rows in (
        ("reasoner.jsonl", build(reasoner, 0.78, seed=7)),
        ("terse.jsonl", build(terse, 0.70, seed=11)),
    ):
        with open(here / name, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {name} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
