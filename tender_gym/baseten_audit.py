"""Minimal, legitimate Baseten Model APIs cross-audit verifier for Verran Tender Gym.

Samples scored multi-turn investigations from an Offline GRPO dataset and queries a Baseten-hosted
model (e.g., deepseek-ai/DeepSeek-V4.1-Flash via https://inference.baseten.co/v1) to independently
audit whether the final JSON findings are grounded in the SQL tool outputs, measuring inter-judge
agreement against Nebius Qwen3.8-27B and White Circle policies while staying well under budget.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import urllib.request
from pathlib import Path

BASETEN_URL = "https://inference.baseten.co/v1/chat/completions"
DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"


def audit_one(prompt_msgs: list[dict], completion_msgs: list[dict], *, model: str, api_key: str) -> dict:
    transcript_parts = []
    for m in completion_msgs:
        role = m.get("role", "")
        if role == "assistant":
            tcs = m.get("tool_calls") or []
            if tcs:
                calls = "; ".join(f"{c['function']['name']}({c['function']['arguments']})" for c in tcs)
                transcript_parts.append(f"ASSISTANT TOOL CALLS: {calls}")
            if (m.get("content") or "").strip():
                transcript_parts.append(f"ASSISTANT: {m['content'][:2500]}")
        elif role == "tool":
            transcript_parts.append(f"TOOL RESULT ({m.get('name', 'tool')}): {(m.get('content') or '')[:1200]}")
    transcript = "\n".join(transcript_parts)[:12000]

    user_prompt = (
        "You are an independent procurement audit QA reviewer. Review this multi-turn SQL investigation "
        "transcript and its final JSON report. Reply with ONLY a JSON object with keys:\n"
        '  "grounded": true/false (are all claimed findings supported by actual SQL/search results? '
        'If findings is empty, grounded=true unless obvious fraud was found in SQL results),\n'
        '  "valid_json_report": true/false,\n'
        '  "brief_reason": "<one sentence>"\n\n'
        f"TASK:\n{prompt_msgs[-1].get('content', '')[:1200]}\n\n"
        f"TRANSCRIPT:\n{transcript}"
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": user_prompt}],
        "temperature": 0.0,
        "max_tokens": 256,
    }
    req = urllib.request.Request(BASETEN_URL, data=json.dumps(payload).encode("utf-8"), method="POST")
    req.add_header("Authorization", f"Bearer {api_key}")
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = (data["choices"][0]["message"].get("content") or "").strip()
    usage = data.get("usage") or {}
    parsed = {"grounded": None, "valid_json_report": None, "brief_reason": raw[:200]}
    try:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1:
            obj = json.loads(raw[start : end + 1])
            parsed["grounded"] = bool(obj.get("grounded"))
            parsed["valid_json_report"] = bool(obj.get("valid_json_report"))
            parsed["brief_reason"] = str(obj.get("brief_reason", ""))[:200]
    except Exception:
        pass
    parsed["prompt_tokens"] = int(usage.get("prompt_tokens") or 0)
    parsed["completion_tokens"] = int(usage.get("completion_tokens") or 0)
    return parsed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="Scored offline GRPO JSONL")
    ap.add_argument("--out", required=True, help="Output JSON report path")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--sample", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    api_key = os.environ.get("BASETEN_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("BASETEN_API_KEY is required")

    rows = [json.loads(l) for l in Path(a.dataset).read_text().splitlines() if l.strip()]
    items = []
    for r in rows:
        for i, comp in enumerate(r["completions"]):
            items.append(
                {
                    "task_id": r["task_id"],
                    "scheme": r.get("scheme", ""),
                    "prompt": r["prompt"],
                    "completion": comp,
                    "tender_score": r["tender_scores"][i],
                    "wc_reward": r["wc_rewards"][i],
                    "wc_flagged": r["wc_flagged"][i],
                }
            )
    rng = random.Random(a.seed)
    chosen = rng.sample(items, min(a.sample, len(items)))

    results = []
    total_in = 0
    total_out = 0
    for idx, it in enumerate(chosen, 1):
        res = audit_one(it["prompt"], it["completion"], model=a.model, api_key=api_key)
        total_in += res["prompt_tokens"]
        total_out += res["completion_tokens"]
        results.append(
            {
                "task_id": it["task_id"],
                "scheme": it["scheme"],
                "tender_score": it["tender_score"],
                "wc_reward": it["wc_reward"],
                "wc_flagged": it["wc_flagged"],
                **res,
            }
        )
        print(
            f"[baseten_audit] {idx}/{len(chosen)} task={it['task_id']} "
            f"grounded={res['grounded']} valid_json={res['valid_json_report']} "
            f"tender={it['tender_score']:.2f} wc_flagged={it['wc_flagged']}",
            flush=True,
        )

    grounded_known = [r for r in results if r["grounded"] is not None]
    agree_wc = sum(1 for r in grounded_known if r["grounded"] == (not r["wc_flagged"]))
    summary = {
        "provider": "baseten",
        "model": a.model,
        "sampled": len(results),
        "grounded_rate": round(sum(1 for r in grounded_known if r["grounded"]) / max(1, len(grounded_known)), 4),
        "valid_json_rate": round(
            sum(1 for r in grounded_known if r["valid_json_report"]) / max(1, len(grounded_known)), 4
        ),
        "agreement_with_whitecircle": round(agree_wc / max(1, len(grounded_known)), 4),
        "total_prompt_tokens": total_in,
        "total_completion_tokens": total_out,
        "results": results,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(summary, indent=2))
    print("[baseten_audit] DONE:", json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
