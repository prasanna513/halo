"""3-seed evaluation of a model on the expense_audit statement benchmark.

Works with any OpenAI-compatible /v1/chat/completions endpoint:
  - OpenRouter (https://openrouter.ai/api/v1, OPENROUTER_API_KEY)
  - Nebius Token Factory (https://api.tokenfactory.nebius.com/v1, NEBIUS_API_KEY)
  - Local / Modal vLLM server (http://127.0.0.1:8000/v1, no key required)

Example:
  python expense_audit/scripts/eval_statement_3seed.py \
      --data expense_audit/data/statement_v1/test.jsonl \
      --base-url https://openrouter.ai/api/v1 \
      --api-key-env OPENROUTER_API_KEY \
      --model openai/gpt-oss-20b \
      --seeds 42,43,44 --temperature 0.6 --reasoning-effort low \
      --out expense_audit/runs/eval_v1/openrouter_gptoss20b_base.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fraudrl.dataset import SPLIT_SEEDS, read_jsonl  # noqa: E402
from fraudrl.grader import grade_statement  # noqa: E402
from fraudrl.statement import make_statement_row  # noqa: E402


def load_dotenv(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.exists():
        return env
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        env[k.strip()] = v.strip().strip("'\"")
    return env


def chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    seed: int,
    reasoning_effort: str = "",
    retries: int = 5,
) -> tuple[str, str, dict, str]:
    """Return (content, reasoning, usage, finish_reason)."""
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
    }
    if reasoning_effort:
        if "openrouter.ai" in base_url:
            payload["reasoning"] = {"effort": reasoning_effort}
        else:
            payload["reasoning_effort"] = reasoning_effort
            # Also pass chat_template_kwargs for vLLM harmony template
            if "127.0.0.1" in base_url or "localhost" in base_url:
                payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}

    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    err = ""
    url = base_url.rstrip("/") + "/chat/completions"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=600) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choice = data["choices"][0]
            msg = choice["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
            return content, reasoning, data.get("usage", {}), choice.get("finish_reason") or ""
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:300]
            if e.code in (400, 404):
                return f"<error {e.code} {detail}>", "", {}, "error"
            err = f"{e.code} {detail}"
        except (OSError, KeyError, ValueError) as e:
            err = repr(e)
        time.sleep(min(2**attempt, 16))
    return f"<error {err}>", "", {}, "error"


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data",
        default="builtin:test",
        help="Path to test.jsonl, 'builtin:test' (deterministic 100-statement stdlib split), or HF dataset id with --hf-split",
    )
    p.add_argument("--hf-split", default="", help="If set, load --data from HuggingFace datasets with this split")
    p.add_argument("--n-builtin", type=int, default=100, help="Number of statements when --data builtin:test")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--api-key-env", default="", help="Env var name holding Bearer token (optional for local vLLM)")
    p.add_argument("--env-file", default=str(Path(__file__).resolve().parents[2] / ".env"))
    p.add_argument("--model", required=True)
    p.add_argument("--limit", type=int, default=0, help="0 = all rows")
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--out", default="")
    args = p.parse_args()

    api_key = ""
    if args.api_key_env:
        dotenv = load_dotenv(Path(args.env_file))
        api_key = os.environ.get(args.api_key_env) or dotenv.get(args.api_key_env) or ""
        if not api_key:
            raise SystemExit(f"Missing API key in env or {args.env_file}: {args.api_key_env}")

    if args.data == "builtin:test":
        rows = [make_statement_row(SPLIT_SEEDS["test"] + i, "test") for i in range(args.n_builtin)]
    elif args.hf_split:
        from datasets import load_dataset
        ds = load_dataset(args.data, split=args.hf_split)
        rows = [dict(r) for r in ds]
        for r in rows:
            if isinstance(r.get("answer"), str):
                r["answer"] = json.loads(r["answer"])
    else:
        rows = read_jsonl(args.data)

    if args.limit > 0:
        rows = rows[: args.limit]

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    jobs = [(seed, idx, row) for seed in seeds for idx, row in enumerate(rows)]

    t0 = time.time()
    completed = 0

    def run_one(job):
        seed, idx, row = job
        # Derive a deterministic per-row seed so every row gets an independent sample per seed
        req_seed = seed * 10000 + idx
        content, reasoning, usage, finish = chat_completion(
            args.base_url,
            api_key,
            args.model,
            row["messages"],
            args.max_tokens,
            args.temperature,
            req_seed,
            args.reasoning_effort,
        )
        g = grade_statement(content, row["answer"])
        return {
            "seed": seed,
            "id": row["id"],
            "difficulty": row["difficulty"],
            "reward": g["reward"],
            "precision": g["precision"],
            "recall": g["recall"],
            "valid": g["valid"],
            "missed": g["missed"],
            "extra": g["extra"],
            "finish_reason": finish,
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "reasoning_chars": len(reasoning),
            "content_chars": len(content),
        }

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(run_one, jobs):
            results.append(r)
            completed += 1
            if completed % 50 == 0 or completed == len(jobs):
                print(f"[eval] {completed}/{len(jobs)} done ({time.time() - t0:.1f}s)", flush=True)

    per_seed = {}
    for seed in seeds:
        srows = [r for r in results if r["seed"] == seed and r["finish_reason"] != "error"]
        by_diff = defaultdict(list)
        missed_by_flag = defaultdict(int)
        extra_by_flag = defaultdict(int)
        for r in srows:
            by_diff[r["difficulty"]].append(r["reward"])
            for _, fl in r["missed"]:
                missed_by_flag[fl] += 1
            for _, fl in r["extra"]:
                extra_by_flag[fl] += 1
        per_seed[str(seed)] = {
            "scored": len(srows),
            "errors": len(rows) - len(srows),
            "f1": round(mean([r["reward"] for r in srows]), 4),
            "precision": round(mean([r["precision"] for r in srows]), 4),
            "recall": round(mean([r["recall"] for r in srows]), 4),
            "perfect": round(mean([float(r["reward"] == 1.0) for r in srows]), 4),
            "unparseable": sum(not r["valid"] for r in srows),
            "truncated": sum(r["finish_reason"] == "length" for r in srows),
            "mean_completion_tokens": round(mean([r["completion_tokens"] for r in srows]), 1),
            "by_difficulty": {k: round(mean(v), 4) for k, v in sorted(by_diff.items())},
            "missed_by_flag": dict(sorted(missed_by_flag.items(), key=lambda kv: -kv[1])),
            "extra_by_flag": dict(sorted(extra_by_flag.items(), key=lambda kv: -kv[1])),
        }

    seed_f1s = [per_seed[str(s)]["f1"] for s in seeds]
    seed_precs = [per_seed[str(s)]["precision"] for s in seeds]
    seed_recs = [per_seed[str(s)]["recall"] for s in seeds]
    seed_perfs = [per_seed[str(s)]["perfect"] for s in seeds]
    diffs = sorted({r["difficulty"] for r in rows})
    diff_means = {
        d: round(mean([per_seed[str(s)]["by_difficulty"].get(d, 0.0) for s in seeds]), 4)
        for d in diffs
    }

    summary = {
        "model": args.model,
        "base_url": args.base_url,
        "n_statements": len(rows),
        "seeds": seeds,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "reasoning_effort": args.reasoning_effort,
        "elapsed_sec": round(time.time() - t0, 1),
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in results),
        "total_completion_tokens": sum(r["completion_tokens"] for r in results),
        "mean_f1": round(mean(seed_f1s), 4),
        "std_f1": round(std(seed_f1s), 4),
        "mean_precision": round(mean(seed_precs), 4),
        "mean_recall": round(mean(seed_recs), 4),
        "mean_perfect": round(mean(seed_perfs), 4),
        "mean_by_difficulty": diff_means,
        "per_seed": per_seed,
    }
    print(json.dumps(summary, indent=2))

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"summary": summary, "rows": results}, indent=2))
        print(f"Saved eval report -> {out_path}")


if __name__ == "__main__":
    main()
