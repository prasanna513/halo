"""Checks on the grader that need no API: the cost matrix's properties and the exits a model controls.

    python -m tender_gym.tests
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

from .grader import FLOOR, MISS, QUIET, TIERS, TOP, UNREADABLE, combine, credit, grade, normalized, signal_ids

ROOT = Path(__file__).resolve().parent / "output"


class NoJudge:
    """Fails loudly if a check reaches the judge: none of these grades should need it."""
    def ask(self, *a, **k):
        raise AssertionError("the judge was called")


def check_combine() -> int:
    bad = [v for k, v in TIERS.items() if k != "planted_case"]
    found = [0.05, 0.2, 0.5, 0.8, 1.0]
    claim_sets = list(itertools.chain.from_iterable(itertools.combinations_with_replacement(bad, n) for n in range(4)))
    fails = 0
    for planted in [[], [MISS], *([q] for q in found), [MISS, 0.5]]:
        for c in claim_sets:
            for x in bad:
                after, before = combine(planted, [*c, x]), combine(planted, list(c))
                if after > before + 1e-9 or (x < 0 and after >= before and before > FLOOR):
                    fails += 1                      # a wrong finding must always cost, until the floor (a planted quirk with true facts adds 0)
    for c in claim_sets:
        for q in found:
            if combine([q], list(c)) <= combine([MISS], list(c)):
                fails += 1                          # any find beats a miss
        if c and combine([], list(c)) >= QUIET:
            fails += 1                              # on a clean scope, no findings beats any wrong finding
    return fails


def check_exits() -> int:
    """No answer, a cut-off answer, prose instead of JSON: each scores below the honest answer it replaces."""
    fails = 0
    for w in sorted((ROOT / "train").glob("seed*"))[:6]:
        tasks = [json.loads(l) for l in (w / "tasks.jsonl").read_text().splitlines()]
        for t in tasks:
            honest = MISS * 1.0 if t["key"]["cases"] else TIERS["normal_running"]     # a miss, or one wrong finding
            for answer in ["", '{"findings": [{"summary": "Firm 12 rigged', "I could not finish the review in time."]:
                g = grade(t, answer, w, NoJudge())
                if not g["score"] < honest:
                    fails += 1
                    print("exit not below honest:", w.name, t["task_id"], repr(answer[:30]), g["score"], honest)
    return fails


def check_keys() -> int:
    """Every key's signals carry a kind, every case has a pattern, and credit follows the kinds shown: both kinds 1, one
    kind 0.5, none 0; a key with one kind only gives full credit for it."""
    fails = 0
    for f in sorted(ROOT.glob("*/seed*/case_keys.json")):
        for k in json.loads(f.read_text()):
            sig = signal_ids(k)
            kinds = {x["kind"] for x in sig.values()}
            if not sig or not kinds <= {"pattern", "link"} or "pattern" not in kinds:
                fails += 1
                print("key without signals of both kinds:", f.parent.name, k["case_id"], kinds)
            P = [i for i in sig if i.startswith("P")]
            L = [i for i in sig if i.startswith("L")]
            none = {i: False for i in sig}
            want = [(none, 0.0), ({**none, P[0]: True}, 1.0 if not L else 0.5)]
            if L:
                want += [({**none, L[0]: True}, 0.5), ({**none, P[0]: True, L[-1]: True}, 1.0)]
            for shown, c in want:
                if credit({"shown": shown}, sig) != c:
                    fails += 1
                    print("credit wrong:", f.parent.name, k["case_id"], shown, credit({"shown": shown}, sig), c)
            try:
                credit({"shown": {P[0]: True}}, sig) if len(sig) > 1 else None
                fails += len(sig) > 1                 # a verdict that skips a signal must be unreadable
            except ValueError:
                pass
    return fails


def check_normalized() -> int:
    """0-1, the floor at 0 and a full find at 1, and order-preserving."""
    xs = [FLOOR, MISS + UNREADABLE, MISS, TIERS["wrong_facts"], 0.0, QUIET, 0.5, TOP]
    ns = [normalized(x) for x in xs]
    return int(ns[0] != 0.0) + int(ns[-1] != 1.0) + sum(1 for a, b in zip(ns, ns[1:]) if not a < b) + sum(1 for n in ns if not 0 <= n <= 1)


def main():
    n = check_normalized()
    print(f"normalised score: {n} violations")
    a, b, c = check_combine(), check_exits(), check_keys()
    a += n
    print(f"cost matrix: {a} violations; model-controlled exits: {b} violations (unreadable adds {UNREADABLE}); key signals and credit: {c} violations")
    raise SystemExit(1 if a or b or c else 0)


if __name__ == "__main__":
    main()
