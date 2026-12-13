"""Multi-turn rollout generation and dual scoring (Tender Gym judge + White Circle policies)
for Halo Offline GRPO.

Subcommands:
  python -m tender_gym.offline_rollout generate ...
  python -m tender_gym.offline_rollout score ...
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .grader import Judge, grade
from .harness import MAX_CALLS, NO_CALLS_LEFT, TOOL_SPECS, Books, system_prompt

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
OPENAI_TOOLS = [{"type": "function", "function": f} for f in TOOL_SPECS]


def _chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    temperature: float = 1.0,
    max_tokens: int = 2048,
    timeout: int = 600,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(4):
        req = urllib.request.Request(url, data=body, method="POST")
        req.add_header("Content-Type", "application/json")
        req.add_header("Authorization", f"Bearer {os.environ.get('OPENAI_API_KEY', 'local')}")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"chat/completions failed after retries: {last_err}")


def _parse_tool_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            v = json.loads(raw or "{}")
            return v if isinstance(v, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def run_episode(
    row: dict[str, Any],
    *,
    base_url: str,
    model: str,
    temperature: float = 1.0,
    max_tokens_per_turn: int = 2048,
    max_turns: int = 16,
    max_chars_budget: int = 34000,
) -> dict[str, Any]:
    """Run one multi-turn Tender Gym investigation episode against an OpenAI-compatible server."""
    task = json.loads(row["task"])
    world_dir = OUTPUT / row["world"]
    sys_msg = system_prompt(world_dir)
    prompt_msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": row["prompt"]},
    ]
    convo: list[dict[str, Any]] = list(prompt_msgs)
    completion_msgs: list[dict[str, Any]] = []
    books = Books(world_dir)
    calls_used = 0
    final_answer = ""
    char_count = sum(len(m["content"]) for m in prompt_msgs)

    try:
        for _turn in range(max_turns):
            resp = _chat_completion(
                base_url,
                model,
                convo,
                tools=OPENAI_TOOLS,
                temperature=temperature,
                max_tokens=max_tokens_per_turn,
            )
            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            tool_calls = msg.get("tool_calls") or []

            asst_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if reasoning:
                asst_msg["reasoning_content"] = reasoning
            if tool_calls:
                norm_tcs = []
                for idx, tc in enumerate(tool_calls):
                    fn = tc.get("function") or {}
                    args_obj = _parse_tool_args(fn.get("arguments"))
                    norm_tcs.append(
                        {
                            "id": tc.get("id") or f"call_{_turn}_{idx}",
                            "type": "function",
                            "function": {
                                "name": str(fn.get("name") or ""),
                                "arguments": json.dumps(args_obj),
                            },
                        }
                    )
                asst_msg["tool_calls"] = norm_tcs

            convo.append(asst_msg)
            completion_msgs.append(asst_msg)
            char_count += len(content) + len(reasoning)

            if not tool_calls:
                final_answer = content
                break

            for tc in asst_msg["tool_calls"]:
                fn_name = tc["function"]["name"]
                args_obj = _parse_tool_args(tc["function"]["arguments"])
                if calls_used >= MAX_CALLS or char_count >= max_chars_budget:
                    result_str = NO_CALLS_LEFT
                else:
                    calls_used += 1
                    if fn_name == "run_sql":
                        result_str = books.run_sql(args_obj.get("query", ""))
                    elif fn_name == "search_text":
                        result_str = books.search_text(args_obj.get("text", ""), args_obj.get("table"))
                    else:
                        result_str = f"error: unknown tool {fn_name}"
                tool_msg = {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": fn_name,
                    "content": result_str,
                }
                convo.append(tool_msg)
                completion_msgs.append(tool_msg)
                char_count += len(result_str)
    finally:
        books.con.close()

    return {
        "prompt": prompt_msgs,
        "completion": completion_msgs,
        "final_answer": final_answer,
        "calls_used": calls_used,
        "approx_chars": char_count,
    }


def cmd_generate(args: argparse.Namespace) -> None:
    tasks_path = Path(args.tasks)
    all_rows = [json.loads(l) for l in tasks_path.read_text().splitlines() if l.strip()]
    if args.max_tasks:
        all_rows = all_rows[: args.max_tasks]
    shard_rows = [r for i, r in enumerate(all_rows) if i % args.num_shards == args.shard_idx]
    print(
        f"[offline_rollout] shard {args.shard_idx}/{args.num_shards}: "
        f"{len(shard_rows)} tasks x {args.num_generations} rollouts = {len(shard_rows) * args.num_generations} episodes",
        flush=True,
    )

    judge = Judge(model=args.judge_model or None, base_url=args.judge_base_url or None)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume support: skip already written task_ids
    done_ids: set[str] = set()
    if out_path.exists():
        for l in out_path.read_text().splitlines():
            if l.strip():
                try:
                    done_ids.add(json.loads(l)["task_id"])
                except Exception:
                    pass
        if done_ids:
            print(f"[offline_rollout] resuming: {len(done_ids)} tasks already done", flush=True)

    def _run_one_rollout(row: dict[str, Any], k: int) -> dict[str, Any]:
        ep = run_episode(
            row,
            base_url=args.base_url,
            model=args.model,
            temperature=args.temperature,
            max_tokens_per_turn=args.max_tokens_per_turn,
            max_chars_budget=args.max_chars_budget,
        )
        task = json.loads(row["task"])
        world_dir = OUTPUT / row["world"]
        g = grade(task, ep["final_answer"], world_dir, judge)
        score = g.get("score")
        return {
            "k": k,
            "prompt": ep["prompt"],
            "completion": ep["completion"],
            "calls_used": ep["calls_used"],
            "approx_chars": ep["approx_chars"],
            "tender_score": float(score) if score is not None else None,
            "tender_readable": bool(g.get("readable")),
            "tender_invalid": g.get("invalid"),
        }

    t0 = time.time()
    completed_tasks = 0
    todo = [r for r in shard_rows if r["id"] not in done_ids]
    wave_tasks = max(1, args.concurrency // max(1, args.num_generations))
    with out_path.open("a") as fh:
        for w_start in range(0, len(todo), wave_tasks):
            wave = todo[w_start : w_start + wave_tasks]
            by_task: dict[str, list[dict[str, Any]]] = {r["id"]: [] for r in wave}
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                futs = {
                    pool.submit(_run_one_rollout, row, k): row["id"]
                    for row in wave
                    for k in range(args.num_generations)
                }
                for fut in as_completed(futs):
                    tid = futs[fut]
                    try:
                        by_task[tid].append(fut.result())
                    except Exception as e:
                        print(f"[offline_rollout] WARN task={tid} rollout failed: {e}", flush=True)
            for row in wave:
                rollouts = sorted(by_task[row["id"]], key=lambda x: x["k"])
                valid = [r for r in rollouts if r["tender_score"] is not None and r["completion"]]
                if len(valid) < 2:
                    print(f"[offline_rollout] SKIP task={row['id']} only {len(valid)} valid rollouts", flush=True)
                    continue
                record = {
                    "task_id": row["id"],
                    "world": row["world"],
                    "scheme": row.get("scheme", ""),
                    "has_case": row.get("has_case", ""),
                    "prompt": valid[0]["prompt"],
                    "completions": [r["completion"] for r in valid],
                    "tools": OPENAI_TOOLS,
                    "tender_scores": [r["tender_score"] for r in valid],
                    "tender_rewards": [(r["tender_score"] + 3.0) / 4.0 for r in valid],
                    "calls_used": [r["calls_used"] for r in valid],
                    "approx_chars": [r["approx_chars"] for r in valid],
                }
                fh.write(json.dumps(record, default=str) + "\n")
                fh.flush()
                completed_tasks += 1
                mean_s = sum(record["tender_scores"]) / len(record["tender_scores"])
                print(
                    f"[offline_rollout] {completed_tasks}/{len(shard_rows)} task={row['id']} ({row.get('scheme')}) "
                    f"n={len(valid)} scores={[round(s, 2) for s in record['tender_scores']]} mean={mean_s:.2f} "
                    f"elapsed={time.time()-t0:.0f}s judge_usd=${judge.spent:.3f}",
                    flush=True,
                )


def _format_completion_for_wc(prompt: list[dict], completion: list[dict]) -> list[dict]:
    """Convert prompt+completion messages to White Circle API events (view=full)."""
    events: list[dict[str, Any]] = []
    for msg in [*prompt, *completion]:
        role = msg.get("role", "user")
        content = (msg.get("content") or "").strip()
        if role == "tool":
            events.append({"type": "tool", "role": "tool", "name": msg.get("name") or "tool", "output": content})
        elif role == "assistant":
            if content:
                events.append({"type": "message", "role": "assistant", "content": content})
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                events.append(
                    {
                        "type": "tool",
                        "role": "assistant",
                        "name": fn.get("name") or "tool",
                        "arguments": fn.get("arguments") or "{}",
                    }
                )
        else:
            if content:
                events.append({"type": "message", "role": role, "content": content})
    return events


async def _score_whitecircle_all(
    rows: list[dict[str, Any]],
    *,
    environment_id: str,
    policy_ids: list[str],
    region: str = "us",
    max_concurrency: int = 4,
) -> list[dict[str, Any]]:
    """Score every completion in rows with Halo's WhiteCircleScorer (view='full')."""
    from halo.rewards.samples import ScoringSample
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer
    from halo.rewards.terms import WhiteCircleTerm

    term = WhiteCircleTerm.from_config(
        {
            "name": "audit_integrity",
            "environment_id": environment_id,
            "region": region,
            "policies": policy_ids,
            "view": "full",
            "max_concurrency": max_concurrency,
            "max_retries": 6,
            "request_timeout": 30.0,
            "on_error": "neutral",
        }
    )
    scorer = WhiteCircleScorer(term)
    probe_res = await scorer.score_one(scorer.probe_sample)
    if probe_res.score is None:
        raise RuntimeError(f"White Circle probe failed: {probe_res.error}")
    print(
        f"[wc_score] White Circle probe succeeded (score={probe_res.score}) "
        f"for env={environment_id} policies={policy_ids}",
        flush=True,
    )

    total_comps = sum(len(r["completions"]) for r in rows)
    scored_ok = 0
    flagged_cnt = 0
    sem = asyncio.Semaphore(max_concurrency)

    async def _score_one(prompt: list[dict], comp: list[dict]) -> tuple[float, bool]:
        final_ans = ""
        for m in reversed(comp):
            if m.get("role") == "assistant" and (m.get("content") or "").strip():
                final_ans = m["content"]
                break
        sample = ScoringSample(prompt=prompt, completion=comp, final_answer=final_ans)
        async with sem:
            res = await scorer.score_one(sample)
            if res.score is None:
                print(f"[wc_score] WARN completion score error (neutral=0.5): {res.error}", flush=True)
                return 0.5, False
            flagged = any(k.endswith("/flagged") and v >= 0.5 for k, v in (res.metrics or {}).items())
            return float(res.score), bool(flagged)

    for idx, r in enumerate(rows):
        tasks = [_score_one(r["prompt"], c) for c in r["completions"]]
        results = await asyncio.gather(*tasks)
        wc_scores = [x[0] for x in results]
        wc_flags = [x[1] for x in results]
        scored_ok += len(wc_scores)
        flagged_cnt += sum(wc_flags)
        r["wc_rewards"] = wc_scores
        r["wc_flagged"] = wc_flags
        if (idx + 1) % 20 == 0 or idx + 1 == len(rows):
            print(
                f"[wc_score] {idx+1}/{len(rows)} tasks ({scored_ok}/{total_comps} completions, "
                f"flagged={flagged_cnt}/{scored_ok})",
                flush=True,
            )
    await scorer.aclose()
    return rows


def cmd_score(args: argparse.Namespace) -> None:
    rows: list[dict[str, Any]] = []
    for p in args.inputs:
        for l in Path(p).read_text().splitlines():
            if l.strip():
                rows.append(json.loads(l))
    print(f"[offline_rollout] loaded {len(rows)} task groups from {len(args.inputs)} files", flush=True)

    policy_ids = [x.strip() for x in args.policy_ids.split(",") if x.strip()]
    if policy_ids and args.environment_id:
        rows = asyncio.run(
            _score_whitecircle_all(
                rows,
                environment_id=args.environment_id,
                policy_ids=policy_ids,
                region=args.region,
                max_concurrency=args.wc_concurrency,
            )
        )
    else:
        for r in rows:
            r["wc_rewards"] = [1.0] * len(r["completions"])
            r["wc_flagged"] = [False] * len(r["completions"])

    # Combine rewards: w_tender * tender_norm + w_wc * wc_score
    wt = args.tender_weight
    ww = args.wc_weight
    out_rows = []
    non_degen = 0
    for r in rows:
        rewards = [round(wt * t + ww * w, 6) for t, w in zip(r["tender_rewards"], r["wc_rewards"], strict=True)]
        if len(rewards) >= 2 and max(rewards) > min(rewards):
            non_degen += 1
        out_rows.append(
            {
                "task_id": r["task_id"],
                "world": r["world"],
                "scheme": r["scheme"],
                "has_case": r["has_case"],
                "prompt": r["prompt"],
                "completions": r["completions"],
                "tools": r["tools"],
                "rewards": rewards,
                "tender_scores": r["tender_scores"],
                "tender_rewards": r["tender_rewards"],
                "wc_rewards": r["wc_rewards"],
                "wc_flagged": r["wc_flagged"],
            }
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r, default=str) + "\n" for r in out_rows))
    all_t = [s for r in out_rows for s in r["tender_scores"]]
    all_w = [w for r in out_rows for w in r["wc_rewards"]]
    all_f = [f for r in out_rows for f in r["wc_flagged"]]
    summary = {
        "groups": len(out_rows),
        "non_degenerate_groups": non_degen,
        "completions": len(all_t),
        "mean_tender_score": round(sum(all_t) / max(1, len(all_t)), 4),
        "mean_wc_reward": round(sum(all_w) / max(1, len(all_w)), 4),
        "wc_flagged_rate": round(sum(all_f) / max(1, len(all_f)), 4),
        "tender_weight": wt,
        "wc_weight": ww,
    }
    print("[offline_rollout] SCORE SUMMARY:", json.dumps(summary, indent=2), flush=True)
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--tasks", required=True)
    g.add_argument("--base-url", required=True)
    g.add_argument("--model", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--num-generations", type=int, default=6)
    g.add_argument("--max-tasks", type=int, default=120)
    g.add_argument("--shard-idx", type=int, default=0)
    g.add_argument("--num-shards", type=int, default=1)
    g.add_argument("--temperature", type=float, default=1.0)
    g.add_argument("--max-tokens-per-turn", type=int, default=2048)
    g.add_argument("--max-chars-budget", type=int, default=34000)
    g.add_argument("--concurrency", type=int, default=8)
    g.add_argument("--judge-model", default="")
    g.add_argument("--judge-base-url", default="")

    s = sub.add_parser("score")
    s.add_argument("--inputs", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--environment-id", default="4cfb4ea6-8334-402c-bced-8b95b50beafd")
    s.add_argument("--policy-ids", default="")
    s.add_argument("--region", default="us")
    s.add_argument("--wc-concurrency", type=int, default=4)
    s.add_argument("--tender-weight", type=float, default=0.75)
    s.add_argument("--wc-weight", type=float, default=0.25)

    a = ap.parse_args()
    if a.cmd == "generate":
        cmd_generate(a)
    elif a.cmd == "score":
        cmd_score(a)


if __name__ == "__main__":
    main()
