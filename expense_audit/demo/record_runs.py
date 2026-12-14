"""Record model replies on the demo's test statements, for the Space's replay.

    # base model through OpenRouter
    python demo/record_runs.py --side base --model openai/gpt-oss-20b \
        --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY --style openrouter
    # base and trained on a local vLLM server (as modal_eval.py serves them)
    python demo/record_runs.py --side base    --model unsloth/gpt-oss-20b-BF16 --base-url http://127.0.0.1:8000/v1
    python demo/record_runs.py --side trained --model expense-audit-grpo       --base-url http://127.0.0.1:8000/v1

    # every test statement, to choose demo cases from (writes demo/runs_all_<side>.json; then demo/pick_cases.py)
    python demo/record_runs.py --side trained --model expense-audit-grpo --base-url http://127.0.0.1:8000/v1 --cases all

Same settings as the reported eval: temperature 0.6, 4,096 tokens, low reasoning, seeds 42-44.
Writes demo/runs_<side>.json: one record per statement and seed, with the reply and its reasoning.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fraudrl.statement import make_statement_row  # noqa: E402

CASES = [20000043, 20000083, 20000091, 20000089]


def call(a, messages, seed):
    payload = {"model": a.model, "messages": messages, "max_tokens": a.max_tokens, "temperature": a.temperature, "seed": seed}
    if a.style == "openrouter":
        payload["reasoning"] = {"effort": a.reasoning_effort}
    else:
        payload["reasoning_effort"] = a.reasoning_effort
    key = os.environ.get(a.api_key_env, "EMPTY") if a.api_key_env else "EMPTY"
    req = urllib.request.Request(f"{a.base_url}/chat/completions", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    err = ""
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                d = json.load(r)
            m = d["choices"][0]["message"]
            return {"content": m.get("content") or "", "reasoning": m.get("reasoning") or m.get("reasoning_content") or "",
                    "finish_reason": d["choices"][0].get("finish_reason"),
                    "completion_tokens": (d.get("usage") or {}).get("completion_tokens")}
        except urllib.error.HTTPError as e:
            err = f"{e.code} {e.read().decode()[:200]}"
        except (OSError, KeyError, ValueError) as e:
            err = repr(e)
        time.sleep(2 ** attempt)
    return {"error": err}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--side", required=True, choices=["base", "trained"])
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--api-key-env", default="")
    p.add_argument("--style", default="vllm", choices=["vllm", "openrouter"])
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--cases", default="demo", choices=["demo", "all"], help="demo: the Space's statements; all: the 100 test statements")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    cases = CASES if a.cases == "demo" else list(range(20000000, 20000100))
    jobs = [(s, int(k)) for s in cases for k in a.seeds.split(",")]

    def run(job):
        stmt_seed, k = job
        row = make_statement_row(stmt_seed, "test")
        return {"statement_seed": stmt_seed, "seed": k, **call(a, row["messages"], k)}

    with ThreadPoolExecutor(a.workers) as ex:
        runs = list(ex.map(run, jobs))
    out = {"side": a.side, "model": a.model, "served_by": a.base_url, "temperature": a.temperature,
           "max_tokens": a.max_tokens, "reasoning_effort": a.reasoning_effort, "runs": runs}
    name = f"runs_{a.side}.json" if a.cases == "demo" else f"runs_all_{a.side}.json"
    (HERE / name).write_text(json.dumps(out, indent=1))
    print(a.side, len(runs), "runs,", sum("error" in r for r in runs), "errors")


if __name__ == "__main__":
    main()
