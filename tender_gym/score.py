"""One command that scores a model on the tender gym: Halo's eval script with this environment registered
(tender_gym.halo_run), against the model on a chat-completions server such as vLLM, then the summary from
tender_gym.metrics: F1 with precision and recall, the score at the natural mix (-3 to +1), finds by scheme, false alarms.

    python -m tender_gym.score --model Qwen/Qwen3.5-9B --base_url http://localhost:8000/v1 [--eval_set test|val] [--tries 4] [--seed 1]
    python -m tender_gym.score --summarize results.json

Run it from the folder that holds tender_gym/, with HALO_ROOT at a Halo checkout. Sampling as in training: temperature
1.0, top_p 1.0, 8,192 new tokens a turn, 12 tool calls. The grader's judge, Qwen3.8-27B with thinking off, is set by
TENDER_JUDGE_MODEL and TENDER_JUDGE_BASE_URL (eval.sh serves it beside the model); unset, it is Nebius Token Factory's,
with NEBIUS_API_KEY.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .metrics import summarize

ROOT = Path(__file__).resolve().parent
SETS = {"test": ROOT / "output" / "halo_eval.jsonl", "val": ROOT / "output" / "halo_val.jsonl"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--base_url", default="http://localhost:8000/v1")
    ap.add_argument("--api_key", default="EMPTY")
    ap.add_argument("--eval_set", default="test", choices=sorted(SETS))
    ap.add_argument("--dataset", help="any eval file instead, e.g. one built on fresh test worlds with halo_data eval-set")
    ap.add_argument("--tries", type=int, default=4)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out", default="tender_eval.json")
    ap.add_argument("--summarize", help="only sum up an existing results file")
    a = ap.parse_args()
    if a.summarize:
        print(json.dumps(summarize(json.loads(Path(a.summarize).read_text())), indent=1))
        return
    if not a.model:
        ap.error("--model is required")
    out = Path(a.out).resolve()
    cmd = [sys.executable, "-m", "tender_gym.halo_run", "eval", "--env_type", "tender_gym", "--dataset", str(Path(a.dataset).resolve() if a.dataset else SETS[a.eval_set]),
           "--context_fields", "world", "task", "--id_field", "id", "--group_by", "has_case",
           "--base_url", a.base_url, "--api_key", a.api_key, "--model", a.model,
           "--num_samples", str(a.tries), "--max_workers", os.environ.get("TENDER_MAX_WORKERS", "64"), "--temperature", "1.0", "--top_p", "1.0", "--max_tokens", os.environ.get("TENDER_MAX_TOKENS", "8192"),
           "--request_timeout", "600", "--env_kwargs", json.dumps({"worlds_root": str(ROOT / "output")}),
           "--output_path", str(out), "--save_trajectories", str(out.with_suffix(".jsonl"))]
    if a.seed is not None:
        cmd += ["--seed", str(a.seed)]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT.parent), os.environ.get("PYTHONPATH", "")]))}
    subprocess.run(cmd, check=True, env=env, cwd=os.environ.get("HALO_ROOT") or None)
    print(json.dumps(summarize(json.loads(out.read_text())), indent=1))


if __name__ == "__main__":
    main()
