"""The warm start: Qwen3.8-27B's investigations of training tasks, kept only where the grader says they are right, as
supervised data for Qwen3.5-9B before RL. Teaches that the digging is possible (covers are tied in the registry); RL then
does the rest.

    python -m tender_gym.warmstart generate [round]   # teacher runs on Nebius Token Factory -> output/warmstart/runs/
    python -m tender_gym.warmstart select [round]     # grade, repair a missing closing brace, keep the right ones -> kept[_round].jsonl
    python -m tender_gym.warmstart sft [round]        # kept runs -> sft[_round].jsonl, conversations in the RL episode's shape
Rounds: ws2 (8 Dec, every training world), s1 (9 Dec, the validation worlds left out), s2 (9 Dec, s1 plus 48 teaching-only worlds).

Tasks (8 Dec 2026): every training cover task x 2 tries, every split task x 1, 100 clean tasks x 1 (bid rotation is out,
as in halo_data). Kept: fraud runs whose finding earns full evidence credit (a pattern and a link shown) with no extra
finding the grader marks wrong, and clean runs that report nothing. The teacher's reasoning is kept with every turn.
Teacher: Qwen/Qwen3.8-27B (Apache-2.0) on Nebius, reasoning effort medium, temperature 1.0, the same prompt and tools as RL.
"""
from __future__ import annotations

import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import harness as H
from .grader import GRADER_VERSION, Judge, grade, read_report
from .halo_data import rows

ROOT = Path(__file__).resolve().parent / "output"
OUT = ROOT / "warmstart"
TEACHER, VIA = "Qwen/Qwen3.8-27B", "nebius"
CLEAN_N, SEED = 100, 17
# Rounds of teaching. ws2 (8 Dec): every training world. s1 (9 Dec): the validation worlds (halo_data.VAL_SEEDS) are left out of
# the teacher's tasks and of training, so rounds are compared on tasks no round has seen; covers get 4 tries, splits 2, and
# 80 more clean tasks keep quiet runs near 40% of the kept set.
ROUNDS = {"ws2": dict(tries={"cover_bids": 2, "split_purchase": 1, "clean": 1}, exclude_val=False, extra_clean=0),
          "s1": dict(tries={"cover_bids": 4, "split_purchase": 2, "clean": 1}, exclude_val=True, extra_clean=80),
          # s2 (9 Dec): 48 more worlds built for teaching only (output/teach, seeds 49-96, training name pools), never in RL's
          # task files, validation or test; its kept runs join s1's, so the set grows with new tasks, not repeats. Fraud-heavy
          # (Ankit, 9 Dec): quiet runs 15% of the set, from s1's, to teach reporting; RL after it brings false alarms down.
          "s2": dict(tries={"cover_bids": 4, "split_purchase": 2, "clean": 1}, split="teach", clean_n=0, also_kept=["s1"], clean_share=0.15)}
TRIES = ROUNDS["ws2"]["tries"]


def plan(round_name: str = "ws2") -> list:
    """(row, try) pairs: every cover and split task (validation worlds left out where the round says), ws2's fixed draw
    of clean tasks, and for later rounds a further draw of clean tasks."""
    from .halo_data import VAL_SEEDS
    cfg = ROUNDS[round_name]
    if cfg.get("split") == "teach":
        rs = rows("teach")
        clean = sorted(r["id"] for r in rs if r["scheme"] == "clean")
        pick = set(random.Random(SEED + 4).sample(clean, min(cfg["clean_n"], len(clean))))
        return [(r, k) for r in rs if r["scheme"] != "clean" or r["id"] in pick for k in range(cfg["tries"].get(r["scheme"], 0))]
    val = {f"train/seed{s}" for s in VAL_SEEDS} if cfg["exclude_val"] else set()
    rs = [r for r in rows("train") if r["world"] not in val]
    all_clean = [r for r in rows("train") if r["scheme"] == "clean"]
    pick = {r["id"] for r in random.Random(SEED).sample(all_clean, CLEAN_N)}
    rest = sorted(r["id"] for r in rs if r["scheme"] == "clean" and r["id"] not in pick)
    pick |= set(random.Random(SEED + 2).sample(rest, min(cfg["extra_clean"], len(rest))))
    return [(r, k) for r in rs if r["scheme"] != "clean" or r["id"] in pick for k in range(cfg["tries"].get(r["scheme"], 0))]


def one(row: dict, k: int, judge: Judge) -> dict:
    out = OUT / "runs" / f"{row['id'].replace('/', '-')}-k{k}.json"
    if out.exists():
        return json.loads(out.read_text())
    task, world = json.loads(row["task"]), ROOT / row["world"]
    res = H.solve(task, world, model=TEACHER, effort="medium", budget=20.0, temperature=1.0, via=VIA)
    g = grade(task, res["answer"], world, judge) if not res["infra_error"] else None
    d = dict(id=row["id"], scheme=row["scheme"], k=k, teacher=TEACHER, via=VIA, result=res, grade=g, grader=GRADER_VERSION)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d, default=str))
    print(f"{row['id']:22} {row['scheme']:14} k{k} score={(g or {}).get('score')} findings={(g or {}).get('findings')} "
          f"calls={res['calls']} ${res['usd']:.3f} {res['exit']} {res['infra_error'] or ''}", flush=True)
    return d


def generate(round_name: str = "ws2", workers: int = 12):
    jobs = plan(round_name)
    J = Judge()
    print(f"{len(jobs)} teacher runs planned", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda a: one(*a, J), jobs))
    print(f"DONE {len(res)} runs; teacher ${sum(r['result']['usd'] for r in res):.2f} (estimated: Token Factory reports no cost); "
          f"judge {J.calls} calls ${J.spent:.3f}", flush=True)


def repair(answer: str) -> str | None:
    """A report missing only its last closing bracket(s), the one format slip the teacher makes: the shortest fix that
    reads. The kept row is trained on the repaired text, so the student learns to close its JSON."""
    a = (answer or "").strip().removeprefix("```json").removesuffix("```").strip()
    for fix in (a, a + "}", a + "]}", a + "}]}"):
        if read_report(fix) is not None:
            return fix
    return None


def select(round_name: str = "ws2") -> dict:
    """Grade what needs it again (a repaired report), then keep the right runs of the round's plan: kept[_<round>].jsonl."""
    J = Judge()
    kept, stats = [], {}
    want = {f"{r['id'].replace('/', '-')}-k{k}.json" for r, k in plan(round_name)}
    for f in sorted((OUT / "runs").glob("*.json")):
        if f.name not in want:
            continue
        d = json.loads(f.read_text())
        s = stats.setdefault(d["scheme"], {"runs": 0, "infra": 0, "repaired": 0, "kept": 0})
        s["runs"] += 1
        g, answer = d.get("grade"), d["result"]["answer"]
        if g is None or d["result"].get("infra_error"):
            s["infra"] += 1
            continue
        if not g.get("readable"):
            fixed = repair(answer)
            if fixed is None:
                continue
            if "grade_repaired" not in d:
                world = ROOT / d["id"].rsplit("/", 1)[0]
                task = json.loads(next(r["task"] for r in rows(d["id"].split("/")[0]) if r["id"] == d["id"]))
                d["grade_repaired"] = grade(task, fixed, world, J)
                f.write_text(json.dumps(d, default=str))
            g, answer = d["grade_repaired"], fixed
            s["repaired"] += 1
        planted = [u for u in g["units"] if u["kind"] == "planted"]
        extra_wrong = [u for u in g["units"] if u["kind"] == "claimed" and (u.get("score") or 0) < 0]
        if d["scheme"] == "clean":
            ok = g.get("findings") == 0
        else:
            ok = bool(planted) and all((u.get("judge") or 0) >= 1.0 and u["score"] > -2 for u in planted) and not extra_wrong
        if ok:
            s["kept"] += 1
            kept.append(dict(id=d["id"], scheme=d["scheme"], k=d["k"], answer=answer, messages=d["result"]["messages"],
                             reasoning=d["result"]["reasoning"], score=g["score"], teacher=d["teacher"]))
    suffix = "" if round_name == "ws2" else f"_{round_name}"
    (OUT / f"kept{suffix}.jsonl").write_text("".join(json.dumps(x, default=str) + "\n" for x in kept))
    info = dict(round=round_name, teacher=TEACHER, grader=GRADER_VERSION, **ROUNDS[round_name], by_scheme=stats, kept=len(kept),
                distinct_tasks=len({x["id"] for x in kept}), judge_usd=round(J.spent, 4))
    (OUT / f"kept{suffix}.info.json").write_text(json.dumps(info, indent=1))
    return info


def _args(a):
    """A call's arguments as a mapping (Qwen3.5's template iterates them); text that is not a JSON object stays text."""
    if isinstance(a, dict):
        return a
    try:
        v = json.loads(a or "{}")
        return v if isinstance(v, dict) else a
    except (TypeError, json.JSONDecodeError):
        return a


def sft_row(x: dict) -> dict:
    """One kept run as an SFT row in the shape the RL episode renders: the same system prompt, the task message, then
    the teacher's turns (reasoning as reasoning_content, tool calls in chat-completions form) and the tool results. The teacher's
    harness nudged it with a user message when its calls ran out; RL never sends one (calls past the budget come back as
    NO_CALLS_LEFT), and a later user message would also drop the earlier turns' reasoning in Qwen3.5's template, so it is
    left out and refused calls read as RL's refusal. The last turn is the (repaired) report."""
    from .harness import NO_CALLS_LEFT
    msgs, thoughts, out, t = x["messages"], x["reasoning"], [], 0
    for m in msgs:
        role = m["role"]
        if role == "user" and out and out[-1]["role"] != "system":
            continue                                      # the teacher harness's out-of-calls nudge
        if role == "assistant":
            a = {"role": "assistant", "content": m.get("content") or "", "reasoning_content": (thoughts[t] if t < len(thoughts) else "").strip()}
            t += 1
            if m.get("tool_calls"):
                a["tool_calls"] = [{"id": c["id"], "type": "function", "function": {"name": c["function"]["name"], "arguments": _args(c["function"]["arguments"])}}
                                   for c in m["tool_calls"]]
            out.append(a)
        elif role == "tool":
            c = m.get("content") or ""
            out.append({"role": "tool", "tool_call_id": m.get("tool_call_id"), "content": NO_CALLS_LEFT if c.startswith("error: no calls left") else c})
        else:
            out.append({"role": role, "content": m.get("content") or ""})
    last = next(i for i in range(len(out) - 1, -1, -1) if out[i]["role"] == "assistant")
    out[last] = {**out[last], "content": x["answer"]}      # the report as kept (a missing closing bracket added)
    out[last].pop("tool_calls", None)
    return {"messages": out, "tools": [{"type": "function", "function": f} for f in H.TOOL_SPECS], "id": x["id"], "scheme": x["scheme"]}


def build_sft(round_name: str = "ws2", clean_share: float | None = None, seed: int = 23) -> dict:
    """kept[_<round>].jsonl -> sft[_<round>].jsonl, one conversation per kept run. Quiet clean runs are capped at clean_share
    of the set (a fraud-heavy set teaches accusing; a clean-heavy one, silence)."""
    suffix = "" if round_name == "ws2" else f"_{round_name}"
    clean_share = clean_share if clean_share is not None else ROUNDS[round_name].get("clean_share", 0.4)
    kept = [json.loads(l) for l in (OUT / f"kept{suffix}.jsonl").read_text().splitlines()]
    for other in ROUNDS[round_name].get("also_kept", []):
        kept += [json.loads(l) for l in (OUT / f"kept_{other}.jsonl").read_text().splitlines()]
    fraud = [x for x in kept if x["scheme"] != "clean"]
    clean = [x for x in kept if x["scheme"] == "clean"]
    if round_name != "ws2":
        cap = int(round(clean_share / (1 - clean_share) * len(fraud)))
        clean = random.Random(seed).sample(clean, min(cap, len(clean)))
    rows_ = [sft_row(x) for x in fraud + clean]
    random.Random(seed).shuffle(rows_)
    (OUT / f"sft{suffix}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_))
    import collections
    return dict(rows=len(rows_), by_scheme=dict(collections.Counter(r["scheme"] for r in rows_)),
                assistant_turns=sum(1 for r in rows_ for m in r["messages"] if m["role"] == "assistant"),
                with_reasoning=sum(1 for r in rows_ for m in r["messages"] if m["role"] == "assistant" and m["reasoning_content"]))


if __name__ == "__main__":
    rnd = sys.argv[2] if len(sys.argv) > 2 else "ws2"
    if sys.argv[1:2] == ["generate"]:
        generate(rnd)
    elif sys.argv[1:2] == ["select"]:
        print(json.dumps(select(rnd), indent=1))
    elif sys.argv[1:2] == ["sft"]:
        print(json.dumps(build_sft(rnd), indent=1))
    else:
        print(__doc__)
