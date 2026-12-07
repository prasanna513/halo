"""Probe a model on the full-context statement audit: mean score, and the spread across repeated samples.

    python scripts/probe_statement.py --data data/statement/test.jsonl \
        --model accounts/fireworks/models/inkling-2-mini --limit 60 --out runs/probe/inkling_t0.jsonl
    python scripts/probe_statement.py --data data/statement/test.jsonl \
        --model accounts/fireworks/models/inkling-2-mini --limit 24 --samples 8 --temperature 1.0 \
        --out runs/probe/inkling_spread.jsonl

With --samples > 1 it also reports how many statements gave differing rewards across their samples, which is
what a group-based RL method needs in order to learn from a statement.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from fraudrl.dataset import read_jsonl  # noqa: E402
from fraudrl.grader import grade_statement  # noqa: E402


def chat(base_url, model, messages, max_tokens, temperature, reasoning_effort="", extra=None, retries=5):
    """One chat completion. Returns (text, usage, finish_reason); finish_reason is "error" after all retries."""
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    payload.update(extra or {})
    body = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json",
               "Authorization": f"Bearer {os.environ.get('FIREWORKS_API_KEY', 'proxy-injected')}"}
    err = ""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(f"{base_url}/chat/completions", body, headers)
            with urllib.request.urlopen(req, timeout=900) as r:
                data = json.load(r)
            choice = data["choices"][0]
            return choice["message"].get("content") or "", data.get("usage", {}), choice.get("finish_reason")
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return f"<error {e.code} {e.read().decode()[:200]}>", {}, "error"
            err = f"{e.code} {e.read().decode()[:200]}"
        except (OSError, KeyError, ValueError) as e:
            err = repr(e)
        time.sleep(2 ** attempt)
    return f"<error {err}>", {}, "error"


def mean(xs):
    return round(sum(xs) / len(xs), 3) if xs else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default="https://api.fireworks.ai/inference/v1")
    p.add_argument("--limit", type=int, default=60)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=16000)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--reasoning-effort", default="", help="low | medium | high; empty keeps the default")
    p.add_argument("--extra", default="", help='JSON merged into the request, e.g. {"reasoning": {"enabled": false}}')
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out")
    a = p.parse_args()

    req_extra = json.loads(a.extra) if a.extra else None
    rows = read_jsonl(a.data)[: a.limit]
    jobs = [(row, s) for row in rows for s in range(a.samples)]

    def run(job):
        row, s = job
        text, usage, finish = chat(a.base_url, a.model, row["messages"], a.max_tokens, a.temperature,
                                   a.reasoning_effort, req_extra)
        g = grade_statement(text, row["answer"])
        return {"id": row["id"], "sample": s, "difficulty": row["difficulty"], "reward": g["reward"],
                "precision": g["precision"], "recall": g["recall"], "valid": g["valid"],
                "missed": g["missed"], "extra": g["extra"], "finish_reason": finish,
                "completion_tokens": usage.get("completion_tokens", 0), "completion": text}

    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(run, jobs))

    ok = [r for r in results if r["finish_reason"] != "error"]
    by = defaultdict(list)
    for r in ok:
        by["all"].append(r["reward"])
        by[r["difficulty"]].append(r["reward"])
    missed, extra = defaultdict(int), defaultdict(int)
    for r in ok:
        for _, flag in r["missed"]:
            missed[flag] += 1
        for _, flag in r["extra"]:
            extra[flag] += 1
    summary = {
        "model": a.model, "statements": len(rows), "samples": a.samples, "temperature": a.temperature,
        "max_tokens": a.max_tokens, "reasoning_effort": a.reasoning_effort, "request_extra": req_extra, "scored": len(ok), "errors": len(results) - len(ok),
        "reward": {k: mean(v) for k, v in sorted(by.items())},
        "precision": mean([r["precision"] for r in ok]), "recall": mean([r["recall"] for r in ok]),
        "perfect": mean([r["reward"] == 1.0 for r in ok]),
        "unparseable": sum(not r["valid"] for r in ok),
        "truncated": sum(r["finish_reason"] == "length" for r in ok),
        "mean_completion_tokens": round(sum(r["completion_tokens"] for r in ok) / max(len(ok), 1)),
        "missed_by_flag": dict(sorted(missed.items(), key=lambda kv: -kv[1])),
        "extra_by_flag": dict(sorted(extra.items(), key=lambda kv: -kv[1])),
    }
    if a.samples > 1:
        groups = defaultdict(list)
        for r in ok:
            groups[r["id"]].append(r["reward"])
        full = [v for v in groups.values() if len(v) == a.samples]
        summary["spread"] = {
            "groups": len(full),
            "with_differing_rewards": sum(len(set(v)) > 1 for v in full),
            "all_perfect": sum(all(x == 1.0 for x in v) for v in full),
            "all_zero": sum(all(x == 0.0 for x in v) for v in full),
            "mean_range": mean([max(v) - min(v) for v in full]),
        }
    print(json.dumps(summary, indent=1))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            f.write(json.dumps({"summary": summary}) + "\n")
            for r in results:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
