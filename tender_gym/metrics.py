"""Detection scores for a run's tries, as a fraud screen is judged: recall (fraud caught with its evidence), false-alarm
rate, precision at the natural mix, F1 and F2. Silence scores 0 on every F; F2 weighs a missed fraud twice a false alarm.

A try on a task with a case is a true positive when the case is credited (its signals shown, full or half credit) and a
miss otherwise; a try on a clean task is a false alarm when it reports any finding. Precision depends on how many tasks
hold a case, so it is computed at the natural mix (the test set's own share, 21.7%), not the eval set's 23 of 64.
"""
from __future__ import annotations

NATURAL_SHARE = 0.217


def detection(found: int, fraud_tries: int, false_alarms: int, clean_tries: int, share: float = NATURAL_SHARE) -> dict:
    recall = found / fraud_tries if fraud_tries else 0.0
    fa_rate = false_alarms / clean_tries if clean_tries else 0.0
    tp, fp = share * recall, (1 - share) * fa_rate
    precision = tp / (tp + fp) if tp + fp else 0.0

    def f(beta: float) -> float:
        b2 = beta * beta
        return (1 + b2) * precision * recall / (b2 * precision + recall) if precision + recall else 0.0
    return {"recall": round(recall, 3), "false_alarm_rate": round(fa_rate, 3), "precision": round(precision, 3),
            "f1": round(f(1.0), 3), "f2": round(f(2.0), 3)}


def summarize(rows: list, root=None) -> dict:
    """A Halo eval file (eval_env.py's per-example results, saved with --output_path) summed up: F1 with precision and
    recall, the score (-3 to +1) at the natural mix, finds by scheme, false alarms. Raw scores, as the grader gives them."""
    import json
    from pathlib import Path
    root = Path(root) if root else Path(__file__).resolve().parent / "output"
    scheme = {}
    for f in ("halo_data/test.jsonl", "halo_data/train.jsonl", "halo_data/teach.jsonl"):
        p = root / f
        if p.exists():
            for line in p.read_text().splitlines():
                r = json.loads(line)
                scheme[r["id"]] = r.get("scheme", "")
    by = {"case": [], "clean": []}
    sch: dict = {}
    fa = 0
    for r in rows:
        for smp in r.get("samples", []):
            if smp.get("reward") is None:
                continue
            g = r.get("group", "clean")
            by[g].append(smp["reward"])
            m = ((((smp.get("trajectory") or {}).get("info") or {}).get("tender") or {}).get("measures") or {})
            if g == "case":
                x = sch.setdefault(scheme.get(r.get("id"), "?"), {"tries": 0, "credited": 0.0})
                x["tries"] += 1
                x["credited"] += m.get("credited", 0) / max(1, m.get("planted", 1))
            else:
                fa += bool(m.get("false_accusation"))
    mean = lambda v: round(sum(v) / len(v), 3) if v else None
    out = {"detection": detection(round(sum(x["credited"] for x in sch.values())), sum(x["tries"] for x in sch.values()), fa, len(by["clean"]))}
    if by["case"] and by["clean"]:
        out["score_natural_mix"] = round(NATURAL_SHARE * mean(by["case"]) + (1 - NATURAL_SHARE) * mean(by["clean"]), 3)
    out |= {f"score_{g}": {"tries": len(v), "mean": mean(v)} for g, v in by.items()}
    out |= {f"credited_{k}": f"{x['credited']:.0f}/{x['tries']}" for k, x in sorted(sch.items())}
    out["false_alarms"] = f"{fa}/{len(by['clean'])}"
    return out
