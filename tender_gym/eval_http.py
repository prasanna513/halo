"""Zero-Halo-dependency HTTP evaluator for Verran Tender Gym.

Runs the exact same multi-turn SQL investigation environment (Books, system_prompt, TOOL_SPECS,
MAX_CALLS=12, evidence-3.4 grade()) against any OpenAI-compatible server (e.g., vLLM inside
vllm-0.32.0-1.3.1 where halo/__init__.py is not installed), and writes the exact list-of-rows
JSON schema consumed by tender_gym.metrics.summarize().
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .grader import Judge, grade
from .metrics import summarize
from .offline_rollout import run_episode

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
DEFAULT_EVAL = OUTPUT / "halo_eval.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base_url", default="http://localhost:8000/v1")
    ap.add_argument("--dataset", default=str(DEFAULT_EVAL))
    ap.add_argument("--tries", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max_workers", type=int, default=32)
    ap.add_argument("--max_tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = [json.loads(l) for l in Path(a.dataset).read_text().splitlines() if l.strip()]
    judge = Judge()
    jobs = [(idx, r, k) for idx, r in enumerate(rows) for k in range(a.tries)]
    by_idx: dict[int, list[dict]] = {idx: [] for idx in range(len(rows))}

    def _run(idx: int, r: dict, k: int) -> tuple[int, dict]:
        try:
            ep = run_episode(
                r,
                base_url=a.base_url,
                model=a.model,
                temperature=a.temperature,
                max_tokens_per_turn=a.max_tokens,
                max_chars_budget=120000,
            )
            task = json.loads(r["task"])
            world_dir = OUTPUT / r["world"]
            g = grade(task, ep["final_answer"], world_dir, judge)
            score = g.get("score")
            sample = {
                "sample_idx": k,
                "reward": float(score) if score is not None else None,
                "trajectory": {
                    "messages": ep["completion"],
                    "info": {
                        "tender": {
                            "score": score,
                            "readable": g.get("readable"),
                            "measures": g.get("measures"),
                            "grader": g.get("grader"),
                            "invalid": g.get("invalid"),
                        }
                    },
                },
            }
            return idx, sample
        except Exception as e:
            return idx, {
                "sample_idx": k,
                "reward": None,
                "error": str(e),
                "trajectory": {"messages": [], "info": {}},
            }

    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=a.max_workers) as pool:
        futs = [pool.submit(_run, idx, r, k) for idx, r, k in jobs]
        for fut in as_completed(futs):
            idx, sample = fut.result()
            by_idx[idx].append(sample)
            done += 1
            if done % 4 == 0 or done == len(jobs):
                print(f"[eval_http] seed={a.seed} {done}/{len(jobs)} episodes ({time.time()-t0:.0f}s)", flush=True)

    out_rows = []
    for idx, r in enumerate(rows):
        smps = sorted(by_idx[idx], key=lambda s: s["sample_idx"])
        out_rows.append({"id": r["id"], "group": r.get("has_case", "clean"), "samples": smps})

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_rows, indent=2, default=str))
    summary = summarize(out_rows)
    print(f"[eval_http] seed={a.seed} SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
