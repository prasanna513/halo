# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3.5-9B`
- Best-use tracks: `modal`, `nebius`
- Team lead: `@prasanna513`
- **Collaborators:** Prasanna (`@prasanna513`, X: `@prasanna513`), Ankit (`@NarangAnkit`), Kiran (`@ratnapukiran`, X: `@ratnapukiran`), Sriman (`@SrimanRatnapu`)
- Branch of the public fork that holds the final code: `tender-gym-hf`

## What changed and why

We integrated Verran Tender Gym (`tender_gym/`) into Halo 1.3.1 (`f46dfdbb`) with clean-checkout, model-agnostic evaluation (`tender_gym/eval_model.sh`, `tender_gym/model_profile.py`, zero-extra-dependency `tender_gym/local_openai_server.py` fallback, and optional `dotenv` imports): a deterministic generator of public-works agencies with a year of tenders, honest market look-alikes, planted bid rigging (cover bids) and split purchases, answer keys, an evidence-based grader (`evidence-3.4`), and a native Halo tool-use environment (`run_sql`, `search_text`, 12 calls). `Qwen/Qwen3.5-9B` is first taught via Halo LoRA SFT (`r=64`, 5 epochs) on 301 graded-correct investigations by `Qwen/Qwen3.8-27B` (Nebius Token Factory), then trained with Halo Environmental GRPO on Modal (`r9_rl.yaml`, stopped at step 22) under an asymmetric grade where a missed fraud costs ~5× a false alarm. Teaching brought the 9B model to the teacher's recall; Environmental GRPO then cut false alarms from `56%` to `26%` while preserving fraud recall.

## Result

F2 on 64 held-out test tasks from 12 disjoint test worlds (`seeds 1001–1012`, 4 tries/task, `temperature=1.0`, `top_p=1.0`, `max_tokens=8192/turn`, 12 tool calls, open-weights `Qwen/Qwen3.8-27B-FP8` judge with thinking off, 1× H200), at the worlds' natural fraud mix (`21.7%`), mean of 3 runs a side: **`0.17` for untrained `Qwen/Qwen3.5-9B`, `0.61` for ours** (per run: base `0.15, 0.14, 0.21`; ours `0.60, 0.67, 0.56`).

- **F2 at 5% fraud:** `0.07` → **`0.36`** | **F2 at 1% fraud:** `0.02` → **`0.11`**
- **F1:** `0.13` → **`0.52`** | **Precision (21.7% mix):** `0.09` → **`0.43`** | **Recall:** `0.21` → **`0.69`**
- **False-alarm rate (lower is better):** `56%` → **`26%`**
- **Mean grade (`-3` to `+1`):** `-0.53` → **`-0.04`**
- **Interactive replay demo (recorded test cases side by side):** `https://huggingface.co/spaces/narangankit86/verran-tender-gym-demo`

## How to reproduce

```bash
bash tender_gym/eval_model.sh narangankit86/verran-tender-gym-qwen3.5-9b
```

Runs on 1× H200 (~28 minutes per run) with no API keys: deterministically rebuilds the 12 test worlds (`seeds 1001–1012`), serves open-weights `Qwen/Qwen3.8-27B-FP8` (thinking off) beside the model via vLLM (or `tender_gym/local_openai_server.py` fallback when `vllm` is absent), and scores via Halo's `eval_env.py`. Training: `torchrun --nproc_per_node=1 scripts/training/sft.py tender_gym/halo_configs/runs/s2e5_sft.yaml`, merge via `scripts/after_training/merge_peft_adapters.py`, then `torchrun --nproc_per_node=1 -m tender_gym.halo_run train tender_gym/halo_configs/runs/r9_rl.yaml` (step-22 checkpoint).

## What it builds on

`Qwen/Qwen3.5-9B` (base model), `Qwen/Qwen3.8-27B` / `Qwen/Qwen3.8-27B-FP8` (Apache-2.0 teacher and open judge), Verran Tender Gym (`https://github.com/NarangAnkit/verran-tender-gym`), and Halo 1.3.1.

## Limits

Synthetic worlds of one process (public tenders, 13 tables) and two scored schemes (cover bids and split purchases; bid rotation is in worlds only). A quarter of clean-task reports still raise a finding (`0.12` precision at 5% fraud), so findings are leads for human auditors rather than conclusions. Evidence verification uses an open LLM judge (`Qwen/Qwen3.8-27B-FP8`) while party precision/recall/value and false-alarm classification are code.

## Acknowledgment

- Rules read and accepted by: `@prasanna513`, 2026-12-13
- Rules read and accepted by: `@ratnapukiran`, 2026-12-13
- Rules read and accepted by: `@NarangAnkit`, 2026-12-13
- Rules read and accepted by: `@SrimanRatnapu`, 2026-12-13
