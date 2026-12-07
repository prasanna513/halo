#!/usr/bin/env python3
"""Evaluate a base model or a sampler checkpoint on Fireworks Serverless Training's sampler.

No deployment needed. Needs the Fireworks cookbook installed (``pip install -e cookbook/training``).

    python scripts/eval_serverless.py --data data/test.jsonl --limit 100 --reasoning low \\
        --out runs/eval/base_low.jsonl
    python scripts/eval_serverless.py --model-path <account>/<run-id>/<checkpoint> ...
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fraudrl.dataset import read_jsonl  # noqa: E402
from fraudrl.grader import grade, grade_statement  # noqa: E402
from training.renderer import get_text_content  # noqa: E402
from training.utils import build_renderer, prepare_sampling_messages  # noqa: E402
from training.utils.rl.rollout import single_turn_renderer_rollout  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from fireworks.training.sdk import FiretitanServiceClient  # noqa: E402
from reasoning import with_reasoning  # noqa: E402


def summarize_statements(results):
    n = len(results)
    by = defaultdict(list)
    for r in results:
        by["all"].append(r["reward"])
        by[r["difficulty"]].append(r["reward"])
    recall = {}
    for flag in sorted({f for r in results for _, f in r["answer"]["findings"]}):
        gold = [(r, (t, f)) for r in results for t, f in r["answer"]["findings"] if f == flag]
        hit = sum(1 for r, pair in gold if r["pred"] is not None and tuple(pair) in set(map(tuple, r["pred"])))
        recall[flag] = round(hit / len(gold), 3)
    return {
        "n": n,
        "reward_f1": {k: round(sum(v) / len(v), 3) for k, v in sorted(by.items())},
        "precision": round(sum(r["precision"] for r in results) / n, 3),
        "recall": round(sum(r["recall"] for r in results) / n, 3),
        "perfect": round(sum(r["reward"] == 1.0 for r in results) / n, 3),
        "unparseable": sum(r["hard_fail"] == "unparseable" for r in results),
        "mean_completion_tokens": round(sum(r["completion_tokens"] for r in results) / n),
        "flag_recall": recall,
    }


def summarize(results):
    if results and results[0].get("task") == "statement":
        return summarize_statements(results)
    n = len(results)
    by = defaultdict(list)
    for r in results:
        by["all"].append(r["reward"])
        by[r["difficulty"]].append(r["reward"])
    fraud = [r for r in results if r["answer"]["decision"] == "REJECT"]
    clean = [r for r in results if r["answer"]["decision"] == "APPROVE"]
    per_flag = {}
    for flag in sorted({f for r in results for f in r["answer"]["flags"]}):
        have = [r for r in results if flag in r["answer"]["flags"]]
        per_flag[flag] = round(sum(r["pred"] is not None and flag in r["pred"]["flags"] for r in have) / len(have), 3)
    return {
        "n": n,
        "reward": {k: round(sum(v) / len(v), 3) for k, v in sorted(by.items())},
        "decision_acc": round(sum(r["decision_correct"] for r in results) / n, 3),
        "flag_f1": round(sum(r["flag_f1"] for r in results) / n, 3),
        "perfect": round(sum(r["reward"] == 1.0 for r in results) / n, 3),
        "approved_fraud_rate": round(sum(r["hard_fail"] == "approved_fraud" for r in fraud) / max(len(fraud), 1), 3),
        "clean_flagged_rate": round(sum(r["pred"] is not None and r["pred"]["decision"] != "APPROVE"
                                        for r in clean) / max(len(clean), 1), 3),
        "unparseable": sum(r["hard_fail"] == "unparseable" for r in results),
        "mean_completion_tokens": round(sum(r["completion_tokens"] for r in results) / n),
        "flag_recall": per_flag,
    }


async def run(args):
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model)
    renderer = build_renderer(tokenizer, args.tokenizer_model, args.renderer_name, load_image_processor=False)
    service = FiretitanServiceClient(api_key=os.environ.get("FIREWORKS_API_KEY", "proxy-injected"),
                                     base_url="https://api.fireworks.ai/training/v1/serverless")
    if args.model_path:
        sampler = service.create_sampling_client(model_path=args.model_path, tokenizer=tokenizer)
    else:
        sampler = service.create_sampling_client(base_model=args.base_model, tokenizer=tokenizer)
    ds = sampler.deployment_sampler
    rows = read_jsonl(args.data)
    if args.difficulty:
        rows = [r for r in rows if r["difficulty"] == args.difficulty]
    rows = rows[: args.limit]
    sem = asyncio.Semaphore(args.concurrency)
    results = []

    async def one(row):
        holder = {}

        async def reward(_row, message, _ok):
            text = get_text_content(message)
            grader = grade_statement if row.get("task") == "statement" else grade
            holder["g"] = grader(text, row["answer"])
            holder["text"] = text
            return holder["g"]["reward"]

        async with sem:
            try:
                out = await single_turn_renderer_rollout(
                    row, renderer=renderer, sample_with_prompt_tokens=ds.sample_with_prompt_tokens,
                    message_builder=lambda r: prepare_sampling_messages(with_reasoning(r["messages"], args.reasoning, args.budget_hint)),
                    reward_fn=reward,
                    sample_kwargs={"temperature": args.temperature, "max_tokens": args.max_tokens, "logprobs": True},
                    tokenizer=tokenizer)
            except Exception as e:  # noqa: BLE001
                print(f"{row['id']}: {e!r}", file=sys.stderr)
                out = None
        g = holder.get("g") or {"reward": 0.0, "valid": False, "decision_correct": False, "flag_f1": 0.0,
                                 "hard_fail": "unparseable", "pred": None}
        ctoks = sum(sum(s.loss_mask) for s in out.segments) if out else 0
        g.setdefault("precision", 0.0)
        g.setdefault("recall", 0.0)
        results.append({"id": row["id"], "task": row.get("task", "transaction"), "difficulty": row["difficulty"],
                        "answer": row["answer"], **g,
                        "completion_tokens": ctoks, "completion": holder.get("text", "")})

    await asyncio.gather(*(one(r) for r in rows))
    sampler.close()
    summary = summarize(results)
    summary.update({"model": args.model_path or args.base_model, "reasoning": args.reasoning,
                    "max_tokens": args.max_tokens, "budget_hint": args.budget_hint})
    print(json.dumps(summary, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            f.write(json.dumps({"summary": summary}) + "\n")
            for r in results:
                f.write(json.dumps(r) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/test.jsonl")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--difficulty", choices=["easy", "medium", "hard"])
    p.add_argument("--base-model", default="accounts/fireworks/models/muse-glimmer-30b")
    p.add_argument("--model-path", help="sampler checkpoint path from save_weights_for_sampler")
    p.add_argument("--tokenizer-model", default="meta-models/Muse-Glimmer-30B")
    p.add_argument("--renderer-name", default="muse_glimmer")
    p.add_argument("--reasoning", default="", help="low | medium | high | xhigh; empty keeps the renderer default")
    p.add_argument("--budget-hint", type=int, default=0, help="tell the model its token budget")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--out")
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
