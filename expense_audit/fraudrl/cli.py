"""Command line: build splits, show a row, score the scripted baselines."""

import argparse
import json
import os
from collections import defaultdict

from .baselines import BASELINES
from .dataset import SPLIT_SEEDS, build, make_row, write_jsonl
from .generator import generate
from .grader import grade


def cmd_build(args):
    os.makedirs(args.out, exist_ok=True)
    for split, n in (("train", args.train), ("validation", args.validation), ("test", args.test)):
        if n:
            path = os.path.join(args.out, f"{split}.jsonl")
            write_jsonl(build(split, n, task=args.task), path)
            print(f"wrote {n} rows to {path}")


def cmd_show(args):
    print(json.dumps(make_row(args.seed, "train"), indent=1))


def cmd_baselines(args):
    start = SPLIT_SEEDS["test"]
    totals = defaultdict(lambda: defaultdict(list))
    for i in range(args.n):
        item = generate(start + i)
        answer = make_row(start + i, "test")["answer"]
        for name, policy in BASELINES.items():
            r = grade(policy(item["case"]), answer)["reward"]
            totals[name]["all"].append(r)
            totals[name][item["meta"]["difficulty"]].append(r)
    cols = ["all", "easy", "medium", "hard"]
    print(f"| policy | {' | '.join(cols)} |\n|---|" + "---:|" * len(cols))
    for name, by in totals.items():
        print(f"| {name} | " + " | ".join(f"{sum(by[c]) / len(by[c]):.3f}" for c in cols) + " |")


def main(argv=None):
    p = argparse.ArgumentParser(prog="fraudrl")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--train", type=int, default=2000)
    b.add_argument("--validation", type=int, default=200)
    b.add_argument("--test", type=int, default=300)
    b.add_argument("--out", default="data")
    b.add_argument("--task", choices=["transaction", "statement"], default="transaction")
    b.set_defaults(func=cmd_build)
    s = sub.add_parser("show")
    s.add_argument("--seed", type=int, default=7)
    s.set_defaults(func=cmd_show)
    bl = sub.add_parser("baselines")
    bl.add_argument("--n", type=int, default=1000)
    bl.set_defaults(func=cmd_baselines)
    args = p.parse_args(argv)
    args.func(args)
