"""Upload the Offline GRPO train dataset and held-out eval dataset to Hugging Face Hub.

Creates/updates:
  - prasanna513/expense-audit-offline-grpo (train split: prompt, completions, rewards, reasoning_effort)
  - prasanna513/expense-audit-eval         (test split: 100 disjoint held-out statements)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--train-jsonl",
        default=str(Path(__file__).resolve().parent.parent / "data" / "offline_grpo_v1" / "offline_grpo_train.jsonl"),
    )
    p.add_argument(
        "--eval-jsonl",
        default=str(Path(__file__).resolve().parent.parent / "data" / "statement_v1" / "test.jsonl"),
    )
    p.add_argument("--train-repo", default="prasanna513/expense-audit-offline-grpo")
    p.add_argument("--eval-repo", default="prasanna513/expense-audit-eval")
    p.add_argument("--env-file", default=str(Path(__file__).resolve().parents[2] / ".env"))
    p.add_argument("--private", action="store_true", default=True)
    args = p.parse_args()

    dotenv = load_dotenv(Path(args.env_file))
    token = os.environ.get("HF_TOKEN") or dotenv.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN missing")

    from huggingface_hub import HfApi

    api = HfApi(token=token)

    # 1. Upload Offline GRPO training dataset (JSONL under data/train.jsonl so load_dataset reads it cleanly)
    train_path = Path(args.train_jsonl)
    assert train_path.exists(), f"Missing {train_path}"
    api.create_repo(repo_id=args.train_repo, repo_type="dataset", private=args.private, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(train_path),
        path_in_repo="data/train.jsonl",
        repo_id=args.train_repo,
        repo_type="dataset",
        commit_message="Upload graded Offline GRPO training dataset (OpenRouter gpt-oss-20b + Nebius gpt-oss-120b)",
    )
    print(f"Uploaded train dataset -> https://huggingface.co/datasets/{args.train_repo}")

    # 2. Upload held-out eval dataset (ensure answer is JSON string for clean Arrow typing)
    eval_path = Path(args.eval_jsonl)
    assert eval_path.exists(), f"Missing {eval_path}"
    eval_rows = [json.loads(line) for line in eval_path.read_text().splitlines() if line.strip()]
    clean_eval_path = eval_path.parent / "test_hf_clean.jsonl"
    with clean_eval_path.open("w") as f:
        for r in eval_rows:
            out = {
                "id": r["id"],
                "difficulty": r["difficulty"],
                "messages": r["messages"],
                "answer": json.dumps(r["answer"]) if not isinstance(r["answer"], str) else r["answer"],
                "seed": int(r["meta"]["seed"]),
                "n_transactions": int(r["meta"]["n_transactions"]),
                "n_findings": int(r["meta"]["n_findings"]),
            }
            f.write(json.dumps(out) + "\n")

    api.create_repo(repo_id=args.eval_repo, repo_type="dataset", private=args.private, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(clean_eval_path),
        path_in_repo="data/test.jsonl",
        repo_id=args.eval_repo,
        repo_type="dataset",
        commit_message="Upload 100-statement held-out eval split (disjoint seeds 20000000..20000099)",
    )
    print(f"Uploaded eval dataset -> https://huggingface.co/datasets/{args.eval_repo}")


if __name__ == "__main__":
    main()
