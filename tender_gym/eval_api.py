"""The held-out eval set (output/halo_eval.jsonl, 64 test tasks) for a model behind an API, through tender_gym.harness,
graded by tender_gym.grader: the same tasks, prompt, tools and grader as the Halo eval of our checkpoints, so the numbers
sit in one table.

    python -m tender_gym.eval_api --model Qwen/Qwen3.8-27B --via nebius --tag qwen3.8-27b --tries 4
    python -m tender_gym.eval_api --model Qwen/Qwen3.8-27B --via nebius --tag qwen3.8-27b-val --eval-set val

Differences from the Halo eval (tender_gym.modal_app.evaluate): the harness caps a turn at 12,000 new tokens (Halo's eval:
8,192), and when the 12 calls run out it asks for the report in a user message (Halo answers the extra calls with
NO_CALLS_LEFT). Same temperature (1.0) and top_p (1.0).
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import harness as H
from .grader import GRADER_VERSION, Judge, grade

ROOT = Path(__file__).resolve().parent / "output"


def summary(results: list) -> dict:
    """The eval summary in the shape of modal_app.eval_summary: per group, per fraud scheme, clean false alarms."""
    test = [json.loads(l) for l in (ROOT / "halo_data" / "test.jsonl").read_text().splitlines()]
    share = sum(r["has_case"] == "case" for r in test) / len(test)
    by = {"case": [], "clean": []}
    sch: dict = {}
    fa = 0
    for d in results:
        g = d.get("grade")
        if not g or g.get("score") is None:
            continue
        m = g.get("measures") or {}
        by[d["has_case"]].append(g["score"])
        if d["has_case"] == "case":
            x = sch.setdefault(d["scheme"], {"tries": 0, "credited": 0, "named": 0, "scores": []})
            x["tries"] += 1
            x["credited"] += m.get("credited", 0) / max(1, m.get("planted", 1))
            x["named"] += m.get("found", 0) / max(1, m.get("planted", 1))
            x["scores"].append(g["score"])
        else:
            fa += bool(m.get("false_accusation"))
    mean = lambda v: round((sum(v) / len(v) + 3.0) / 4.0, 3) if v else None      # scores shown normalised, 0-1 (grader.normalized)
    out = {g: {"n": len(v), "score": mean(v)} for g, v in by.items()}
    if by["case"] and by["clean"]:
        out["natural_mix"] = round(share * mean(by["case"]) + (1 - share) * mean(by["clean"]), 3)     # normalised
    for k, x in sorted(sch.items()):
        out[f"case_{k}"] = {"tries": x["tries"], "credited": f"{x['credited']:.0f}/{x['tries']}", "named_culprit": f"{x['named']:.0f}/{x['tries']}", "score": mean(x["scores"])}
    out["clean_false_alarms"] = f"{fa}/{len(by['clean'])}"
    from tender_gym.metrics import detection                                    # the headline: recall, precision, F1, F2
    out["detection"] = detection(round(sum(x["credited"] for x in sch.values())), sum(x["tries"] for x in sch.values()), fa, len(by["clean"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--via", default="nebius")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tries", type=int, default=4)
    ap.add_argument("--budget", type=float, default=20.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--eval-set", default="test", choices=["test", "val"])   # val: the 12 validation worlds (halo_data.VAL_SEEDS)
    a = ap.parse_args()
    rows = [json.loads(l) for l in (ROOT / ("halo_eval.jsonl" if a.eval_set == "test" else "halo_val.jsonl")).read_text().splitlines()]
    out_dir = ROOT / "eval_api" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    J = Judge()

    def one(row, k):
        f = out_dir / f"{row['id'].replace('/', '-')}-k{k}.json"
        if f.exists():
            return json.loads(f.read_text())
        task, world = json.loads(row["task"]), ROOT / row["world"]
        res = H.solve(task, world, model=a.model, effort="medium", budget=a.budget, temperature=1.0, via=a.via)
        g = grade(task, res["answer"], world, J) if not res["infra_error"] else None
        d = dict(id=row["id"], has_case=row["has_case"], scheme=row["scheme"], k=k, model=a.model, via=a.via, grade=g, grader=GRADER_VERSION,
                 result={x: res[x] for x in ("calls", "turns", "usd", "seconds", "exit", "infra_error", "answer", "tokens", "messages", "reasoning")})
        f.write_text(json.dumps(d, default=str))
        print(f"{row['id']:22} {row['scheme']:14} k{k} score={(g or {}).get('score')} calls={res['calls']} ${res['usd']:.3f} {res['exit']} {res['infra_error'] or ''}", flush=True)
        return d

    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda x: one(*x), [(r, k) for r in rows for k in range(a.tries)]))
    s = summary(res)
    (out_dir / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s))
    print(f"DONE {len(res)} tries; model ${sum(d['result']['usd'] for d in res):.2f} (estimated for nebius); judge {J.calls} calls ${J.spent:.3f}", flush=True)


if __name__ == "__main__":
    main()
