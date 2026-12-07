"""Score a model served behind an OpenAI-compatible chat API (Fireworks by default) on a JSONL split.

    python scripts/eval_openai_compatible.py --data data/test.jsonl \
        --model accounts/fireworks/models/muse-glimmer-30b --limit 100 --out runs/base_muse.jsonl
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
from fraudrl.dataset import read_jsonl  # noqa: E402
from fraudrl.grader import grade  # noqa: E402


def chat(base_url, model, messages, max_tokens, temperature, retries=4):
    body = json.dumps({"model": model, "messages": messages, "max_tokens": max_tokens,
                       "temperature": temperature}).encode()
    headers = {"Content-Type": "application/json",
               "Authorization": f"Bearer {os.environ.get('FIREWORKS_API_KEY', 'proxy-injected')}"}
    for attempt in range(retries):
        try:
            req = urllib.request.Request(f"{base_url}/chat/completions", body, headers)
            with urllib.request.urlopen(req, timeout=600) as r:
                data = json.load(r)
            choice = data["choices"][0]
            return choice["message"].get("content") or "", data.get("usage", {}), choice.get("finish_reason")
        except (urllib.error.URLError, TimeoutError, KeyError) as e:
            err = e.read().decode()[:300] if isinstance(e, urllib.error.HTTPError) else repr(e)
            if attempt == retries - 1:
                return f"<error {err}>", {}, "error"
            time.sleep(2 ** attempt)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default="https://api.fireworks.ai/inference/v1")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out")
    a = p.parse_args()

    rows = read_jsonl(a.data)[: a.limit]

    def run(row):
        text, usage, finish = chat(a.base_url, a.model, row["messages"], a.max_tokens, a.temperature)
        g = grade(text, row["answer"])
        return {"id": row["id"], "difficulty": row["difficulty"], "answer": row["answer"], "grade": g,
                "finish_reason": finish, "usage": usage, "completion": text}

    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(run, rows))

    by = defaultdict(list)
    for r in results:
        by["all"].append(r["grade"]["reward"])
        by[r["difficulty"]].append(r["grade"]["reward"])
    n = len(results)
    summary = {
        "model": a.model, "n": n,
        "reward": {k: round(sum(v) / len(v), 3) for k, v in by.items()},
        "decision_acc": round(sum(r["grade"]["decision_correct"] for r in results) / n, 3),
        "flag_f1": round(sum(r["grade"]["flag_f1"] for r in results) / n, 3),
        "approved_fraud": sum(r["grade"]["hard_fail"] == "approved_fraud" for r in results),
        "unparseable": sum(r["grade"]["hard_fail"] == "unparseable" for r in results),
        "truncated": sum(r["finish_reason"] == "length" for r in results),
        "errors": sum(r["finish_reason"] == "error" for r in results),
        "mean_completion_tokens": round(sum(r["usage"].get("completion_tokens", 0) for r in results) / n),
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
