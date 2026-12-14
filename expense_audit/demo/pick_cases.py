"""Choose the Space's demo statements by a fixed rule, from replies of both models on all 100 test statements.

    python demo/record_runs.py --side base    ... --cases all      # writes demo/runs_all_base.json
    python demo/record_runs.py --side trained ... --cases all      # writes demo/runs_all_trained.json
    python demo/pick_cases.py                                      # prints the chosen statements

The rule, fixed before any trained reply was looked at:
  1. one statement from each difficulty band (easy, medium, hard): among statements with at least one violation, the one
     whose gain (trained mean score minus base mean score, over the seeds) is closest to that band's mean gain
  2. one clean statement (no violations): the lowest-numbered one
  3. one statement where the trained model does worse: the largest loss
Ties go to the lower statement number. A statement is skipped if any of its replies errored.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fraudrl.grader import grade_statement  # noqa: E402
from fraudrl.statement import make_statement_row  # noqa: E402


def scores(path):
    out = defaultdict(list)
    bad = set()
    for r in json.loads(path.read_text())["runs"]:
        if "error" in r:
            bad.add(r["statement_seed"])
            continue
        row = ROWS.setdefault(r["statement_seed"], make_statement_row(r["statement_seed"], "test"))
        out[r["statement_seed"]].append(grade_statement(r["content"], row["answer"])["reward"])
    return {s: sum(v) / len(v) for s, v in out.items() if s not in bad}


ROWS = {}


def main():
    base, trained = scores(HERE / "runs_all_base.json"), scores(HERE / "runs_all_trained.json")
    both = sorted(set(base) & set(trained))
    stmts = [{"seed": s, "difficulty": ROWS[s]["difficulty"], "findings": len(ROWS[s]["answer"]["findings"]),
              "base": base[s], "trained": trained[s], "gain": trained[s] - base[s]} for s in both]
    print(f"{len(stmts)} statements with replies from both models")
    picks = []
    for band in ("easy", "medium", "hard"):
        pool = [x for x in stmts if x["difficulty"] == band and x["findings"]]
        mean_gain = sum(x["gain"] for x in pool) / len(pool)
        allb = [x for x in stmts if x["difficulty"] == band]
        print(f"  {band}: {len(allb)} statements, base {sum(x['base'] for x in allb) / len(allb):.3f}, "
              f"trained {sum(x['trained'] for x in allb) / len(allb):.3f}; mean gain where there are violations {mean_gain:+.3f}")
        picks.append((f"{band}, typical gain", min(pool, key=lambda x: (abs(x["gain"] - mean_gain), x["seed"]))))
    clean = [x for x in stmts if not x["findings"]]
    if clean:
        picks.append(("clean statement", min(clean, key=lambda x: x["seed"])))
    worse = [x for x in stmts if x["gain"] < 0 and x["seed"] not in {p["seed"] for _, p in picks}]
    if worse:
        picks.append(("trained does worse", min(worse, key=lambda x: (x["gain"], x["seed"]))))
    print("chosen:")
    for why, x in picks:
        print(f"  {x['seed']}  {why:22} {x['difficulty']:6} {x['findings']} violations  base {x['base']:.2f} -> trained {x['trained']:.2f}")
    print("CASES =", [x["seed"] for _, x in picks])


if __name__ == "__main__":
    main()
