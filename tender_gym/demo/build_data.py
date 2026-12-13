"""Builds data.json for the replay demo: four held-out test tasks, the first recorded try of each model in full, the
grades of all four tries, and the answer key. Grades are the eval.sh judge's (Qwen3.8-27B, thinking off).

    python build_data.py RUNS_DIR GRADES_DIR
RUNS_DIR holds test_base.json and r9_test.json (Halo eval files of run 1); GRADES_DIR the re-graded tries
(qwen27bnt_<untrained|final>_<task>_k<n>.json)."""
import ast
import json
import re
import sys
from pathlib import Path

RUNS, GRADES = Path(sys.argv[1]), Path(sys.argv[2])
T = Path(__file__).resolve().parents[1] / "output"
CASES = [("test/seed1010/t01", "Cover bids"), ("test/seed1001/t03", "Split purchase"),
         ("test/seed1004/t09", "No fraud"), ("test/seed1006/t03", "A miss")]
SIDES = {"untrained": ("test_base.json", "untrained"), "trained": ("r9_test.json", "final")}
LABEL = {"full": "Found, with evidence", "half": "Found, part of the evidence", "named": "Named the firm, showed nothing",
         "silent": "Missed: reported nothing", "wrong": "Missed: wrong target", "fa": "False alarm",
         "quiet": "Rightly found nothing", "unreadable": "Unreadable report"}


def lit(v):
    return ast.literal_eval(v) if isinstance(v, str) else (v or [])


def cell(v):
    s = "" if v is None else str(v)
    return s if len(s) <= 48 else s[:45] + "…"


def status(g, case):
    m = g.get("measures") or {}
    if g.get("score") is None or not g.get("readable", True):
        return "unreadable"
    if case:
        pl = [u for u in g.get("units") or [] if u.get("kind") == "planted"]
        if (m.get("credited") or 0) > 0:
            return "full" if any((u.get("judge") or 0) >= 1 for u in pl) else "half"
        return "named" if (m.get("named_right") or 0) else ("silent" if not g.get("findings") else "wrong")
    return "fa" if m.get("false_accusation") else "quiet"


def signals(key):
    out, p, l = {}, 0, 0
    for f in key["red_flags"]:
        if f.get("kind") == "pattern":
            p += 1
            out[f"P{p}"] = f
        elif f.get("kind") == "link":
            l += 1
            out[f"L{l}"] = f
    return out


def steps(msgs):
    out, results = [], {m.get("tool_call_id"): m for m in msgs if m["role"] == "tool"}
    for m in msgs:
        if m["role"] != "assistant" or not m.get("tool_calls"):
            continue
        calls = m["tool_calls"] if isinstance(m["tool_calls"], list) else ast.literal_eval(m["tool_calls"])
        for c in calls:
            args = json.loads(c["function"]["arguments"] or "{}")
            res = results.get(c["id"], {}).get("content", "")
            q = args.get("query") or args.get("text") or json.dumps(args)
            try:
                r = json.loads(res)
                out.append(dict(query=q, columns=r.get("columns") or [], rows=[[cell(x) for x in row] for row in (r.get("rows") or [])[:5]],
                                total=r.get("total", len(r.get("rows") or []))))
            except Exception:
                out.append(dict(query=q, note=cell(res)))
    return out


def report(text):
    t = text.strip()
    try:
        d = json.loads(t[t.index("{"): t.rindex("}") + 1])
        return [dict(summary=f.get("summary", ""), parties=[f"{p.get('type')} {p.get('id')}: {p.get('part')}" for p in f.get("parties") or []],
                     flags=[x.get("flag", "") if isinstance(x, dict) else str(x) for x in f.get("red_flags") or []]) for f in d.get("findings") or []]
    except Exception:
        return None


rows = {json.loads(l)["id"]: json.loads(l) for l in open(T / "halo_eval.jsonl")}
runs = {side: {t["id"]: t for t in json.load(open(RUNS / f))} for side, (f, _) in SIDES.items()}
data = []
for tid, title in CASES:
    r = rows[tid]
    case = r["has_case"] == "case"
    world = T / r["world"]
    info = json.loads((world / "world.json").read_text())
    key = None
    if case:
        t_no = tid.rsplit("/", 1)[1]
        k = next(k for k in json.loads((world / "case_keys.json").read_text()) if t_no in k.get("tasks", []) and k["scheme"] != "bid_rotation")
        desc = re.sub(r"(\d+) firm\(s\)", lambda m: m[1] + (" firm" if m[1] == "1" else " firms"), k["scored"].get("description") or k.get("summary") or "")
        key = dict(label=k["scheme_label"], summary=desc, sig=signals(k))
    item = dict(id=tid, title=title, question=r["prompt"], agency=info.get("agency"), year=info.get("year"),
                key=None if not key else dict(label=key["label"], summary=key["summary"],
                                              flags=[dict(id=i, kind=f["kind"], text=f["flag"]) for i, f in key["sig"].items()]),
                system=None, models={})
    for side, (_, gname) in SIDES.items():
        grades = [json.loads((GRADES / f"qwen27bnt_{gname}_{tid.replace('/', '-')}_k{n}.json").read_text())["new"] for n in range(4)]
        g = grades[0]
        shown = set()                     # a signal both of the judge's draws saw
        for u in g.get("units") or []:
            if u.get("kind") == "planted" and u.get("shown"):
                draws = [{x for x, v in (d or {}).items() if v} for d in lit(u["shown"])]
                shown |= set.intersection(*draws) if draws else set()
        s = runs[side][tid]["samples"][0]
        msgs = s["trajectory"]["messages"]
        item["system"] = item["system"] or msgs[0]["content"]
        st = status(g, case)
        item["models"][side] = dict(score=g["score"], status=st, label=LABEL[st],
                                    tries=[dict(score=x["score"], status=status(x, case)) for x in grades],
                                    reasons=[u.get("reason") for u in g.get("units") or [] if u.get("reason")],
                                    shown=sorted(shown), report=report(s["trajectory"]["info"].get("final_response") or ""),
                                    steps=steps(msgs))
    data.append(item)
Path(__file__).with_name("data.json").write_text(json.dumps(data, indent=1))
for d in data:
    print(d["id"], d["title"], {m: (v["score"], v["label"], [x["score"] for x in v["tries"]]) for m, v in d["models"].items()})
