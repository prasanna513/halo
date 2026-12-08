"""Self-contained 3-seed evaluation command for Halo Competition judge reruns.

Runs in ONE command inside the public Halo container with:
  - NO pre-started model server (spawns a temporary local vLLM server if `vllm` is installed,
    otherwise runs direct local PyTorch/Transformers+PEFT generation).
  - NO external dataset library or network dataset download (generates the exact 100 disjoint
    held-out test statements deterministically from pure-stdlib `fraudrl`, byte-identical to
    `prasanna513/expense-audit-eval`, seeds 20000000..20000099).
  - NO API keys, NO extra pip installs, and NO hardcoded local paths.

Examples:
  # Score the base model (3 seeds: 42, 43, 44):
  python3 expense_audit/scripts/run_judge_eval.py --model unsloth/gpt-oss-20b-BF16

  # Score the Halo-trained LoRA adapter (auto-detects adapter_config.json):
  python3 expense_audit/scripts/run_judge_eval.py --model prasanna513/gpt-oss-20b-expense-audit-grpo
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
EXPENSE_AUDIT_DIR = SCRIPT_DIR.parent
REPO_ROOT = EXPENSE_AUDIT_DIR.parent
sys.path.insert(0, str(EXPENSE_AUDIT_DIR))

from fraudrl.dataset import SPLIT_SEEDS, read_jsonl  # noqa: E402
from fraudrl.grader import grade_statement  # noqa: E402
from fraudrl.statement import make_statement_row  # noqa: E402


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _resolve_model(model_arg: str, default_base: str) -> tuple[str, str | None, int]:
    """Return (base_model, adapter_local_path_or_None, lora_rank).

    If `model_arg` is a local directory or public HuggingFace repo containing `adapter_config.json`,
    downloads/resolves it and returns (base_model, adapter_dir, r). Otherwise returns (model_arg, None, 0).
    """
    p = Path(model_arg)
    if p.is_dir():
        cfg_file = p / "adapter_config.json"
        if cfg_file.exists():
            cfg = json.loads(cfg_file.read_text())
            base = cfg.get("base_model_name_or_path") or default_base
            return base, str(p), int(cfg.get("r", 32))
        return str(p), None, 0

    # Check HF Hub without requiring any token (public repos only)
    try:
        from huggingface_hub import hf_hub_download, snapshot_download

        cfg_path = hf_hub_download(repo_id=model_arg, filename="adapter_config.json")
        cfg = json.loads(Path(cfg_path).read_text())
        adapter_dir = snapshot_download(repo_id=model_arg)
        base = cfg.get("base_model_name_or_path") or default_base
        return base, adapter_dir, int(cfg.get("r", 32))
    except Exception:
        return model_arg, None, 0


def _load_eval_rows(data_arg: str, n_statements: int) -> list[dict]:
    if data_arg == "builtin:test":
        return [make_statement_row(SPLIT_SEEDS["test"] + i, "test") for i in range(n_statements)]
    return read_jsonl(data_arg)[:n_statements] if n_statements > 0 else read_jsonl(data_arg)


def _find_chat_template() -> Path:
    candidates = [
        REPO_ROOT / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja",
        Path("/workspace/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"),
        Path("/opt/gpt-oss-harmony.jinja"),
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"gpt-oss-harmony.jinja not found in {candidates}")


def _run_with_vllm(
    base_model: str,
    adapter_dir: str | None,
    lora_rank: int,
    args: argparse.Namespace,
) -> None:
    chat_template = _find_chat_template()
    adapter_name = "evaluated-adapter"
    port = args.port

    vllm_cmd = [
        "vllm",
        "serve",
        base_model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--chat-template",
        str(chat_template),
        "--max-model-len",
        "16384",
        "--gpu-memory-utilization",
        "0.90",
    ]
    if Path("/opt/gpt_oss_reasoning_parser.py").exists():
        vllm_cmd.extend(
            [
                "--reasoning-parser-plugin",
                "/opt/gpt_oss_reasoning_parser.py",
                "--reasoning-parser",
                "openai_gptoss",
            ]
        )
    if adapter_dir:
        max_r = max(16, 2 ** math.ceil(math.log2(max(lora_rank, 1))))
        vllm_cmd.extend(
            [
                "--enable-lora",
                "--max-lora-rank",
                str(max_r),
                "--lora-modules",
                f"{adapter_name}={adapter_dir}",
            ]
        )

    env = os.environ.copy()
    env["VLLM_SERVER_DEV_MODE"] = "0"
    log_path = Path(tempfile.gettempdir()) / f"judge_vllm_{port}.log"
    print("Starting temporary vLLM server:", " ".join(vllm_cmd), flush=True)
    with log_path.open("w") as log_file:
        proc = subprocess.Popen(vllm_cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)
        try:
            ready = False
            for i in range(240):
                if proc.poll() is not None:
                    log_file.flush()
                    tail = log_path.read_text()[-4000:]
                    raise RuntimeError(f"vLLM exited early ({proc.returncode}):\n{tail}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                        if r.status == 200:
                            ready = True
                            print(f"vLLM ready after {i * 2}s", flush=True)
                            break
                except Exception:
                    pass
                time.sleep(2)
            if not ready:
                raise RuntimeError("vLLM did not become ready within 480s")

            eval_cmd = [
                sys.executable,
                str(SCRIPT_DIR / "eval_statement_3seed.py"),
                "--data",
                args.data,
                "--n-builtin",
                str(args.n_statements),
                "--base-url",
                f"http://127.0.0.1:{port}/v1",
                "--model",
                adapter_name if adapter_dir else base_model,
                "--seeds",
                args.seeds,
                "--temperature",
                str(args.temperature),
                "--max-tokens",
                str(args.max_tokens),
                "--reasoning-effort",
                args.reasoning_effort,
                "--workers",
                str(args.workers),
            ]
            if args.out:
                eval_cmd.extend(["--out", args.out])
            subprocess.run(eval_cmd, check=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()


def _extract_final_channel(text: str) -> str:
    marker = "<|channel|>final<|message|>"
    if marker in text:
        text = text.split(marker)[-1]
    for stop in ("<|return|>", "<|end|>"):
        if stop in text:
            text = text.split(stop)[0]
    return text.strip()


def _run_with_transformers(
    base_model: str,
    adapter_dir: str | None,
    args: argparse.Namespace,
) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    chat_template = _find_chat_template().read_text()
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.chat_template = chat_template
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    print(f"Loading base model {base_model} in bf16...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    if adapter_dir:
        from peft import PeftModel

        print(f"Loading PEFT LoRA adapter from {adapter_dir}...", flush=True)
        model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()

    rows = _load_eval_rows(args.data, args.n_statements)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    t0 = time.time()
    results = []

    prompts = [
        tokenizer.apply_chat_template(
            r["messages"],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=args.reasoning_effort,
        )
        for r in rows
    ]

    for seed in seeds:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        for start in range(0, len(rows), args.batch_size):
            batch_rows = rows[start : start + args.batch_size]
            batch_prompts = prompts[start : start + args.batch_size]
            inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(model.device)
            in_len = inputs["input_ids"].shape[1]
            with torch.inference_mode():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_tokens,
                    do_sample=args.temperature > 0.0,
                    temperature=args.temperature if args.temperature > 0.0 else None,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            for row, seq in zip(batch_rows, out_ids):
                gen_tokens = seq[in_len:]
                raw_text = tokenizer.decode(gen_tokens, skip_special_tokens=False)
                content = _extract_final_channel(raw_text)
                g = grade_statement(content, row["answer"])
                results.append(
                    {
                        "seed": seed,
                        "id": row["id"],
                        "difficulty": row["difficulty"],
                        "reward": g["reward"],
                        "precision": g["precision"],
                        "recall": g["recall"],
                        "valid": g["valid"],
                        "missed": g["missed"],
                        "extra": g["extra"],
                        "completion_tokens": int(len(gen_tokens)),
                    }
                )
        print(f"[eval] seed {seed} complete ({time.time() - t0:.1f}s)", flush=True)

    per_seed = {}
    for seed in seeds:
        srows = [r for r in results if r["seed"] == seed]
        by_diff = defaultdict(list)
        for r in srows:
            by_diff[r["difficulty"]].append(r["reward"])
        per_seed[str(seed)] = {
            "scored": len(srows),
            "f1": round(_mean([r["reward"] for r in srows]), 4),
            "precision": round(_mean([r["precision"] for r in srows]), 4),
            "recall": round(_mean([r["recall"] for r in srows]), 4),
            "perfect": round(_mean([float(r["reward"] == 1.0) for r in srows]), 4),
            "by_difficulty": {k: round(_mean(v), 4) for k, v in sorted(by_diff.items())},
        }

    seed_f1s = [per_seed[str(s)]["f1"] for s in seeds]
    summary = {
        "model": args.model,
        "backend": "transformers",
        "n_statements": len(rows),
        "seeds": seeds,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "reasoning_effort": args.reasoning_effort,
        "elapsed_sec": round(time.time() - t0, 1),
        "mean_f1": round(_mean(seed_f1s), 4),
        "std_f1": round(_std(seed_f1s), 4),
        "mean_precision": round(_mean([per_seed[str(s)]["precision"] for s in seeds]), 4),
        "mean_recall": round(_mean([per_seed[str(s)]["recall"] for s in seeds]), 4),
        "mean_perfect": round(_mean([per_seed[str(s)]["perfect"] for s in seeds]), 4),
        "per_seed": per_seed,
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"summary": summary, "rows": results}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="HF repo ID or local path (base model or PEFT LoRA adapter)")
    p.add_argument("--base-model", default="unsloth/gpt-oss-20b-BF16", help="Fallback base model for LoRA adapters")
    p.add_argument("--data", default="builtin:test", help="'builtin:test' (stdlib 100-statement split) or local JSONL")
    p.add_argument("--n-statements", type=int, default=100)
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--backend", choices=["auto", "vllm", "transformers"], default="auto")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--out", default="")
    args = p.parse_args()

    base_model, adapter_dir, lora_rank = _resolve_model(args.model, args.base_model)
    use_vllm = args.backend == "vllm" or (args.backend == "auto" and shutil.which("vllm") is not None)
    if use_vllm:
        _run_with_vllm(base_model, adapter_dir, lora_rank, args)
    else:
        _run_with_transformers(base_model, adapter_dir, args)


if __name__ == "__main__":
    main()
