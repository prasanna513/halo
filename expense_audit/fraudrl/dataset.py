"""Dataset rows: chat messages plus the reference answer, from disjoint seed ranges per split."""

import json

from .generator import generate
from .policy import SYSTEM_PROMPT
from .solver import solve

SPLIT_SEEDS = {"train": 0, "validation": 10_000_000, "test": 20_000_000}


def user_prompt(case: dict) -> str:
    return ("Review this transaction against the spend policy.\n\n"
            + json.dumps(case, indent=1))


def make_row(seed: int, split: str = "train", difficulty: str | None = None) -> dict:
    item = generate(seed, difficulty)
    answer = solve(item["case"])
    return {
        "id": f"{split}-{seed}",
        "split": split,
        "difficulty": item["meta"]["difficulty"],
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": user_prompt(item["case"])}],
        "answer": answer,
        "ground_truth": json.dumps(answer),
        "meta": item["meta"],
    }


def build(split: str, n: int, difficulty: str | None = None, task: str = "transaction"):
    start = SPLIT_SEEDS[split]
    if task == "statement":
        from .statement import make_statement_row
        return [make_statement_row(start + i, split, difficulty) for i in range(n)]
    return [make_row(start + i, split, difficulty) for i in range(n)]


def write_jsonl(rows, path):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
