"""Generate a graded Halo Offline GRPO dataset for expense_audit using OpenRouter + Nebius.

For each training statement:
  - Samples `student_samples` completions from `openai/gpt-oss-20b` via OpenRouter
    (on-policy student trajectories at temperature 1.0, reasoning_effort="low").
  - Samples `teacher_samples` completions from `openai/gpt-oss-120b` via Nebius Token Factory
    (same-family Harmony teacher contrast trajectories at temperature 0.8, reasoning_effort="low").
  - Captures BOTH the `analysis` channel (`thinking`) and `final` channel (`content`) so Halo's
    `gpt-oss-harmony.jinja` template renders the exact channel tokens during Offline GRPO.
  - Grades every completion deterministically with `fraudrl.grader.grade_statement` (exact F1).
  - Writes:
      1. `<out_dir>/offline_grpo_train.jsonl` — Halo Offline GRPO format (`prompt`, `completions`,
         `rewards`, `reasoning_effort`) with degenerate all-equal groups filtered out.
      2. `<out_dir>/raw_rollouts.jsonl` — full provenance, token usage, and per-completion metrics.
      3. `<out_dir>/generation_summary.json` — provider token counts, reward stats, spread metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fraudrl.dataset import read_jsonl  # noqa: E402
from fraudrl.grader import grade_statement  # noqa: E402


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


def sample_one(
    provider: str,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    reasoning_effort: str,
    seed: int,
    retries: int = 5,
) -> dict:
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
    }
    if reasoning_effort:
        if provider == "openrouter":
            payload["reasoning"] = {"effort": reasoning_effort}
        else:
            payload["reasoning_effort"] = reasoning_effort

    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    url = base_url.rstrip("/") + "/chat/completions"
    err = ""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=600) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choice = data["choices"][0]
            msg = choice["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
            usage = data.get("usage", {})
            return {
                "ok": True,
                "content": content,
                "reasoning": reasoning,
                "finish_reason": choice.get("finish_reason") or "",
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
            }
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:300]
            if e.code in (400, 404):
                return {"ok": False, "error": f"{e.code} {detail}"}
            err = f"{e.code} {detail}"
        except (OSError, KeyError, ValueError) as e:
            err = repr(e)
        time.sleep(min(2**attempt, 16))
    return {"ok": False, "error": err}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="Path to train.jsonl")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--env-file", default=str(Path(__file__).resolve().parents[2] / ".env"))
    p.add_argument("--limit", type=int, default=300)
    p.add_argument("--student-samples", type=int, default=6)
    p.add_argument("--teacher-samples", type=int, default=2)
    p.add_argument("--student-model", default="openai/gpt-oss-20b")
    p.add_argument("--teacher-model", default="openai/gpt-oss-120b")
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--seed", type=int, default=1000)
    args = p.parse_args()

    dotenv = load_dotenv(Path(args.env_file))
    or_key = os.environ.get("OPENROUTER_API_KEY") or dotenv.get("OPENROUTER_API_KEY")
    neb_key = os.environ.get("NEBIUS_API_KEY") or dotenv.get("NEBIUS_API_KEY")
    if args.student_samples > 0 and not or_key:
        raise SystemExit("OPENROUTER_API_KEY missing")
    if args.teacher_samples > 0 and not neb_key:
        raise SystemExit("NEBIUS_API_KEY missing")

    rows = read_jsonl(args.data)[: args.limit]
    jobs = []
    for idx, row in enumerate(rows):
        for s in range(args.student_samples):
            jobs.append((idx, row, "openrouter", "https://openrouter.ai/api/v1", or_key,
                         args.student_model, 1.0, args.seed + idx * 100 + s))
        for t in range(args.teacher_samples):
            jobs.append((idx, row, "nebius", "https://api.tokenfactory.nebius.com/v1", neb_key,
                         args.teacher_model, 0.8, args.seed + idx * 100 + 50 + t))

    t0 = time.time()
    done = 0

    def run_job(job):
        idx, row, provider, base_url, api_key, model, temp, req_seed = job
        res = sample_one(
            provider, base_url, api_key, model, row["messages"],
            args.max_tokens, temp, args.reasoning_effort, req_seed,
        )
        if not res["ok"]:
            return {"idx": idx, "id": row["id"], "provider": provider, "model": model, "ok": False, "error": res["error"]}
        g = grade_statement(res["content"], row["answer"])
        return {
            "idx": idx,
            "id": row["id"],
            "difficulty": row["difficulty"],
            "provider": provider,
            "model": model,
            "ok": True,
            "content": res["content"],
            "reasoning": res["reasoning"],
            "finish_reason": res["finish_reason"],
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "reward": g["reward"],
            "precision": g["precision"],
            "recall": g["recall"],
            "valid": g["valid"],
        }

    raw_results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(run_job, jobs):
            raw_results.append(r)
            done += 1
            if done % 100 == 0 or done == len(jobs):
                print(f"[gen] {done}/{len(jobs)} completions ({time.time() - t0:.1f}s)", flush=True)

    by_idx = defaultdict(list)
    for r in raw_results:
        by_idx[r["idx"]].append(r)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "raw_rollouts.jsonl").open("w") as f:
        for r in raw_results:
            f.write(json.dumps(r) + "\n")

    grpo_rows = []
    dropped_degenerate = 0
    dropped_too_small = 0
    for idx, row in enumerate(rows):
        ok_items = [r for r in by_idx[idx] if r["ok"] and r["content"].strip()]
        if len(ok_items) < 2:
            dropped_too_small += 1
            continue
        rewards = [float(r["reward"]) for r in ok_items]
        if len(set(rewards)) < 2:
            dropped_degenerate += 1
            continue
        completions = []
        for r in ok_items:
            msg = {"role": "assistant", "content": r["content"]}
            if r["reasoning"].strip():
                msg["thinking"] = r["reasoning"]
            completions.append([msg])
        grpo_rows.append(
            {
                "id": row["id"],
                "difficulty": row["difficulty"],
                "prompt": row["messages"],
                "completions": completions,
                "rewards": rewards,
                "reasoning_effort": args.reasoning_effort,
            }
        )

    with (out_dir / "offline_grpo_train.jsonl").open("w") as f:
        for r in grpo_rows:
            f.write(json.dumps(r) + "\n")

    provider_stats = {}
    for prov in ("openrouter", "nebius"):
        pr = [r for r in raw_results if r["provider"] == prov and r["ok"]]
        errs = [r for r in raw_results if r["provider"] == prov and not r["ok"]]
        if pr or errs:
            provider_stats[prov] = {
                "model": pr[0]["model"] if pr else "",
                "ok": len(pr),
                "errors": len(errs),
                "mean_reward": round(sum(r["reward"] for r in pr) / max(len(pr), 1), 4),
                "perfect_rate": round(sum(r["reward"] == 1.0 for r in pr) / max(len(pr), 1), 4),
                "with_reasoning": sum(bool(r["reasoning"].strip()) for r in pr),
                "prompt_tokens": sum(r["prompt_tokens"] for r in pr),
                "completion_tokens": sum(r["completion_tokens"] for r in pr),
            }

    summary = {
        "total_prompts": len(rows),
        "kept_grpo_groups": len(grpo_rows),
        "dropped_degenerate": dropped_degenerate,
        "dropped_too_small": dropped_too_small,
        "total_kept_completions": sum(len(r["completions"]) for r in grpo_rows),
        "mean_reward_range": round(
            sum(max(r["rewards"]) - min(r["rewards"]) for r in grpo_rows) / max(len(grpo_rows), 1), 4
        ),
        "elapsed_sec": round(time.time() - t0, 1),
        "providers": provider_stats,
    }
    (out_dir / "generation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
