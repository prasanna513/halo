"""Write Halo async-GRPO datasets for the fraudrl statement environments.

    python integrations/halo/build_dataset.py --out data/halo --train 2000 --test 200

Writes <out>/agent/{train,test}.jsonl (prompt = statement header; the documents come from tools) and
<out>/full/{train,test}.jsonl (prompt = the whole statement). Both carry `answer`, `statement` and
`difficulty`; seeds for train and test come from disjoint ranges.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from fraudrl.agent import make_agent_row  # noqa: E402
from fraudrl.dataset import SPLIT_SEEDS  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/halo")
    p.add_argument("--train", type=int, default=2000)
    p.add_argument("--test", type=int, default=200)
    p.add_argument("--difficulty", choices=["easy", "medium", "hard"])
    a = p.parse_args()
    for split, n in (("train", a.train), ("test", a.test)):
        rows = [make_agent_row(SPLIT_SEEDS[split] + i, split, a.difficulty) for i in range(n)]
        for kind in ("agent", "full"):
            os.makedirs(os.path.join(a.out, kind), exist_ok=True)
            with open(os.path.join(a.out, kind, f"{split}.jsonl"), "w") as f:
                for r in rows:
                    row = {k: r[k] for k in ("id", "prompt", "answer", "statement", "difficulty")}
                    if kind == "full":
                        row["prompt"] = "Audit this statement.\n\n" + json.dumps(json.loads(r["statement"]), indent=1)
                    f.write(json.dumps(row) + "\n")
        print(f"{split}: {n} rows -> {a.out}/agent and {a.out}/full")


if __name__ == "__main__":
    main()
