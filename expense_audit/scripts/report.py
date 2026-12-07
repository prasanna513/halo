"""Summarize a training run's held-out evaluations as a markdown table.

    python scripts/report.py runs/full
"""

import json
import sys
from pathlib import Path


def main(run_dir):
    evals = [json.loads(line) for line in open(Path(run_dir) / "eval_samples.jsonl")]
    steps = [e.get("metrics", {}).get("step") for e in evals]
    cols = ["eval/reward", "eval/reward_easy", "eval/reward_medium", "eval/reward_hard",
            "eval/precision", "eval/recall", "eval/perfect", "eval/unparseable", "eval/mean_completion_chars"]
    names = ["reward (F1)", "easy", "medium", "hard", "precision", "recall", "perfect", "cut off", "answer chars"]
    print("| eval | " + " | ".join(names) + " |")
    print("|---|" + "---:|" * len(names))
    for i, e in enumerate(evals):
        m = e["metrics"]
        label = "base" if i == 0 else f"eval {i}"
        print(f"| {label} | " + " | ".join(f"{m.get(c, float('nan')):.3f}" if c != "eval/mean_completion_chars"
                                            else f"{m.get(c, 0):.0f}" for c in cols) + " |")
    del steps


if __name__ == "__main__":
    main(sys.argv[1])
