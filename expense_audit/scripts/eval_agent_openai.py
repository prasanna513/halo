"""Run the agentic statement audit against an OpenAI-compatible chat endpoint with tool calling.

    python scripts/eval_agent_openai.py --model accounts/fireworks/models/gpt-oss-120b --limit 30

Standard library only. Each episode: system prompt + statement header, then tool calls until the
model replies without one (or max turns), graded by F1 over findings.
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
from fraudrl.agent import AGENT_SYSTEM_PROMPT, TOOL_SPECS, ToolError, call_tool, make_agent_row  # noqa: E402
from fraudrl.dataset import SPLIT_SEEDS  # noqa: E402
from fraudrl.grader import grade_statement  # noqa: E402

TOOLS = [{"type": "function", "function": {
    "name": t["name"], "description": t["description"],
    "parameters": {"type": "object",
                   "properties": {k: {"type": "string", "description": v} for k, v in t["parameters"].items()},
                   "required": list(t["parameters"])}}} for t in TOOL_SPECS]


def post(base_url, body, retries=5):
    data = json.dumps(body).encode()
    headers = {"Content-Type": "application/json",
               "Authorization": f"Bearer {os.environ.get('FIREWORKS_API_KEY', 'proxy-injected')}"}
    for attempt in range(retries):
        try:
            req = urllib.request.Request(f"{base_url}/chat/completions", data, headers)
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.load(r)
        except (urllib.error.URLError, TimeoutError) as e:
            detail = e.read().decode()[:300] if isinstance(e, urllib.error.HTTPError) else repr(e)
            if attempt == retries - 1 or (isinstance(e, urllib.error.HTTPError) and e.code in (400, 401, 404)):
                raise RuntimeError(detail) from e
            time.sleep(2 ** attempt)


def episode(args, row):
    stmt = json.loads(row["statement"])
    messages = [{"role": "system", "content": AGENT_SYSTEM_PROMPT}, {"role": "user", "content": row["prompt"]}]
    calls, tokens, final, error = 0, 0, "", None
    for _turn in range(args.max_turns):
        body = {"model": args.model, "messages": messages, "tools": TOOLS, "max_tokens": args.max_tokens,
                "temperature": args.temperature}
        if args.reasoning_effort:
            body["reasoning_effort"] = args.reasoning_effort
        try:
            resp = post(args.base_url, body)
        except RuntimeError as e:
            error = str(e)
            break
        tokens += resp.get("usage", {}).get("completion_tokens", 0)
        msg = resp["choices"][0]["message"]
        tool_calls = msg.get("tool_calls") or []
        messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
        if not tool_calls:
            final = msg.get("content") or ""
            break
        for tc in tool_calls[: args.max_calls_per_turn]:
            calls += 1
            name = tc["function"]["name"]
            try:
                arguments = json.loads(tc["function"].get("arguments") or "{}")
                out = call_tool(stmt, name, arguments if isinstance(arguments, dict) else {})
            except (ToolError, json.JSONDecodeError) as e:
                out = f"Error: {e}"
            messages.append({"role": "tool", "tool_call_id": tc["id"], "name": name, "content": out})
        for tc in tool_calls[args.max_calls_per_turn:]:
            messages.append({"role": "tool", "tool_call_id": tc["id"], "name": tc["function"]["name"],
                             "content": "Error: not executed; too many calls in one turn"})
    g = grade_statement(final, row["answer"])
    return {"id": row["id"], "difficulty": row["difficulty"], "reward": g["reward"], "precision": g["precision"],
            "recall": g["recall"], "unparseable": g["hard_fail"] == "unparseable", "tool_calls": calls,
            "turns": sum(m["role"] == "assistant" for m in messages), "completion_tokens": tokens,
            "error": error, "missed": g["missed"], "extra": g["extra"], "final": final[-2000:]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default="https://api.fireworks.ai/inference/v1")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("--max-turns", type=int, default=12)
    p.add_argument("--max-calls-per-turn", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--reasoning-effort", default="")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out")
    a = p.parse_args()
    rows = [make_agent_row(SPLIT_SEEDS[a.split] + i, a.split) for i in range(a.limit)]
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda r: episode(a, r), rows))
    by = defaultdict(list)
    for r in res:
        by["all"].append(r["reward"])
        by[r["difficulty"]].append(r["reward"])
    n = len(res)
    summary = {"model": a.model, "n": n, "reasoning_effort": a.reasoning_effort,
               "reward_f1": {k: round(sum(v) / len(v), 3) for k, v in sorted(by.items())},
               "precision": round(sum(r["precision"] for r in res) / n, 3),
               "recall": round(sum(r["recall"] for r in res) / n, 3),
               "unparseable": sum(r["unparseable"] for r in res), "errors": sum(bool(r["error"]) for r in res),
               "mean_tool_calls": round(sum(r["tool_calls"] for r in res) / n, 1),
               "mean_turns": round(sum(r["turns"] for r in res) / n, 1),
               "mean_completion_tokens": round(sum(r["completion_tokens"] for r in res) / n)}
    print(json.dumps(summary, indent=1))
    errs = [r["error"] for r in res if r["error"]]
    if errs:
        print("first error:", errs[0][:300])
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            f.write(json.dumps({"summary": summary}) + "\n")
            for r in res:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
