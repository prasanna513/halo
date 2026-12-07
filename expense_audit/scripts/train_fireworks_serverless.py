#!/usr/bin/env python3
"""GRPO with LoRA on Fireworks Serverless Training, rewarded by the fraudrl grader.

Adapted from the Fireworks cookbook's serverless DeepMath example
(training/examples/rl/deepmath/train_deepmath_serverless.py): the same async serverless recipe,
with this repository's dataset and grader in place of DeepMath's. Run from a Python environment
where the cookbook is installed (``pip install -e cookbook/training``):

    python scripts/train_fireworks_serverless.py --run-dir runs/muse-smoke --max-rows 40 \\
        --prompt-groups-per-step 8 --eval-rows 24

The held-out evaluation runs before training (the base model), every ``--evaluation-interval``
steps, and after the last step, so ``metrics.jsonl`` holds the before/after comparison.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fraudrl.dataset import read_jsonl  # noqa: E402
from fraudrl.grader import grade, grade_statement  # noqa: E402
from reasoning import with_reasoning  # noqa: E402
from training.recipes.async_rl_loop import RolloutFn, RolloutSetup  # noqa: E402
from training.recipes.experiment import async_rl_loop_serverless  # noqa: E402
from training.recipes.experiment.async_rl_loop_serverless import Config  # noqa: E402
from training.renderer import get_text_content  # noqa: E402
from training.utils import WandBConfig, build_renderer, prepare_sampling_messages  # noqa: E402
from training.utils.progress import TerminalProgress  # noqa: E402
from training.utils.rl.heldout import make_heldout_evaluation  # noqa: E402
from training.utils.rl.losses import has_reward_variance  # noqa: E402
from training.utils.rl.rollout import RolloutRun, single_turn_renderer_rollout  # noqa: E402

# Grades of held-out rows, keyed by row id, so the eval metrics can report more than the mean.
# Held-out ids come from the test split and never appear in training rows.
_HELDOUT_GRADES: dict[str, list[dict]] = defaultdict(list)
_HELDOUT_IDS: set[str] = set()
_SAMPLES_LOG = None


def make_rollout_fn(setup: RolloutSetup, *, renderer_name: str = "", reasoning: str = "",
                    budget_hint: int = 0) -> RolloutFn:
    renderer = build_renderer(setup.tokenizer, setup.tokenizer_id, renderer_name, load_image_processor=False)
    sampler = setup.sampler

    async def reward(row: dict, message, _parse_success: bool) -> float:
        text = get_text_content(message)
        g = (grade_statement if row.get("task") == "statement" else grade)(text, row["answer"])
        if row["id"] in _HELDOUT_IDS:
            _HELDOUT_GRADES[row["id"]].append({**g, "difficulty": row["difficulty"],
                                               "answer": row["answer"], "completion": text})
        return g["reward"]

    async def rollout_fn(row: dict) -> RolloutRun | None:
        return await single_turn_renderer_rollout(
            row,
            renderer=renderer,
            sample_with_prompt_tokens=sampler.sample_with_prompt_tokens,
            message_builder=lambda r: prepare_sampling_messages(
                with_reasoning(r["messages"], reasoning, budget_hint)),
            reward_fn=reward,
            sample_kwargs=setup.sample_kwargs,
            tokenizer=setup.tokenizer,
        )

    return rollout_fn


def heldout_metrics(rows, runs) -> dict[str, float]:
    grades = []
    for row in rows:
        grades.extend(_HELDOUT_GRADES.pop(row["id"], []))
    expected = sum(len(r) for r in runs)
    n = max(len(grades), 1)
    by_diff = defaultdict(list)
    for g in grades:
        by_diff[g["difficulty"]].append(g["reward"])
    metrics = {
        "eval/reward": sum(g["reward"] for g in grades) / expected if expected else 0.0,
        "eval/perfect": sum(g["reward"] == 1.0 for g in grades) / n,
        "eval/unparseable": sum(g["hard_fail"] == "unparseable" for g in grades) / n,
        "eval/mean_completion_chars": sum(len(g["completion"]) for g in grades) / n,
        "eval/samples": len(grades),
    }
    for key in ("decision_correct", "flag_f1", "precision", "recall"):
        if grades and key in grades[0]:
            metrics[f"eval/{key}"] = sum(float(g[key]) for g in grades) / n
    for d, rs in by_diff.items():
        metrics[f"eval/reward_{d}"] = sum(rs) / len(rs)
    if _SAMPLES_LOG:
        with open(_SAMPLES_LOG, "a") as f:
            f.write(json.dumps({"time": time.time(), "metrics": metrics, "grades": grades}) + "\n")
    return metrics


def parse_args(argv=None):
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--base-model", default="accounts/fireworks/models/muse-glimmer-30b")
    p.add_argument("--tokenizer-model", default="meta-models/Muse-Glimmer-30B")
    p.add_argument("--renderer-name", default="muse_glimmer")
    p.add_argument("--train-data", default="data/train.jsonl")
    p.add_argument("--eval-data", default="data/test.jsonl")
    p.add_argument("--eval-rows", type=int, default=48)
    p.add_argument("--eval-samples-per-row", type=int, default=2)
    p.add_argument("--max-rows", type=int, default=256, help="training prompts used")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--prompt-groups-per-step", type=int, default=8)
    p.add_argument("--completions-per-prompt", type=int, default=8)
    p.add_argument("--max-concurrency-rollout-sample", type=int, default=64)
    p.add_argument("--max-completion-tokens", type=int, default=2048)
    p.add_argument("--max-seq-len", type=int, default=8192)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--reasoning", default="low", help="Muse reasoning strength named in the system prompt")
    p.add_argument("--budget-hint", type=int, default=0, help="tell the model its token budget (0: no notice)")
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--evaluation-interval", type=int, default=8)
    p.add_argument("--sample-timeout", type=float, default=900.0)
    p.add_argument("--snapshot-prefix", default="fraud")
    p.add_argument("--run-dir", default=f"runs/muse_{int(time.time())}")
    p.add_argument("--wandb-project", default=None)
    return p.parse_args(argv)


def main(argv=None):
    global _SAMPLES_LOG
    args = parse_args(argv)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    _SAMPLES_LOG = str(run_dir / "eval_samples.jsonl")
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2) + "\n")

    train_rows = read_jsonl(args.train_data)[: args.max_rows]
    held_out = read_jsonl(args.eval_data)[: args.eval_rows]
    _HELDOUT_IDS.update(r["id"] for r in held_out)

    config = Config(
        base_model=args.base_model,
        tokenizer_model=args.tokenizer_model,
        learning_rate=args.learning_rate,
        completions_per_prompt=args.completions_per_prompt,
        prompt_groups_per_step=args.prompt_groups_per_step,
        max_completion_tokens=args.max_completion_tokens,
        max_seq_len=args.max_seq_len,
        temperature=args.temperature,
        epochs=args.epochs,
        shuffle=False,
        max_rows=args.max_rows,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        weight_decay=0.0,
        max_concurrency_rollout_sample=args.max_concurrency_rollout_sample,
        min_group_size=2,
        sample_timeout=args.sample_timeout,
        snapshot_prefix=args.snapshot_prefix,
        metrics_file=str(run_dir / "metrics.jsonl"),
        wandb=WandBConfig(project=args.wandb_project) if args.wandb_project else WandBConfig(),
    )
    evaluation_fn = make_heldout_evaluation(
        held_out, samples_per_row=args.eval_samples_per_row, metrics_fn=heldout_metrics,
        max_concurrency=args.max_concurrency_rollout_sample,
    ) if held_out else None

    with TerminalProgress(accuracy_metric="eval/reward") as progress:
        progress.evaluation_samples = len(held_out) * args.eval_samples_per_row
        result = async_rl_loop_serverless.main(
            config,
            rollout_fn_factory=functools.partial(make_rollout_fn, renderer_name=args.renderer_name,
                                                 reasoning=args.reasoning, budget_hint=args.budget_hint),
            dynamic_filter_fn=has_reward_variance,
            evaluation_fn=evaluation_fn,
            evaluation_interval=args.evaluation_interval,
            rows=train_rows,
            progress_fn=progress,
        )
    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    progress.print_summary(result, run_dir=run_dir)


if __name__ == "__main__":
    os.environ.setdefault("FIREWORKS_API_KEY", "proxy-injected")
    main()
