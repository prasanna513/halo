# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Best-use tracks: `modal`, `openrouter`, `nebius`, `firecrawl`
- Team lead: `@prasanna513`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained `openai/gpt-oss-20b` (`unsloth/gpt-oss-20b-BF16`, LoRA `r=32`, `alpha=64`, Flash Attention 4 with live frozen attention sinks and `gpt-oss-harmony.jinja`) using **teacher-assisted Halo Offline GRPO** (`scripts/training/grpo/offline.py`) on a verifiable corporate expense statement audit task (`expense_audit/`). Each statement contains 8–30 transactions plus employee directories, vendor master records, receipts, approvals, and prior-period history; an exact deterministic solver grades `(txn_id, flag)` findings by F1 across 8 real-world spend-policy rules (duplicate receipts, 3-day split purchases, missing receipts over $75, amount mismatches, blocked MCCs, meal caps, self-approval, and shell-vendor employee payout accounts). Because base `openai/gpt-oss-20b` under-reports cross-referencing fraud at `reasoning_effort=low` (F1 `0.4798`), we built a 287-group (2,295-completion) Offline GRPO dataset mixing 6 on-policy `openai/gpt-oss-20b` attempts (OpenRouter) with 2 stronger-model `openai/gpt-oss-120b` teacher contrast attempts (Nebius Token Factory) per prompt — explicitly combining off-policy teacher distillation with group-relative negative pressure against 20B's own errors — preserving both `analysis` (`thinking`) and `final` channels, and trained for 2 epochs (272 steps) on a single Modal B200.

## Result

Headline metric: **statement audit finding F1** on 100 disjoint held-out statements (`prasanna513/expense-audit-eval`, test split, seeds `20000000..20000099`, zero overlap with train), evaluated across **3 seeds (`42, 43, 44`)**, `temperature=0.6`, `max_tokens=4096`, `reasoning_effort=low`, serving both base `unsloth/gpt-oss-20b-BF16` and the trained LoRA adapter (`prasanna513/gpt-oss-20b-expense-audit-grpo@v1-grpo-r32-ep2`) in the same Halo vLLM `0.32.0-1.3.0` server on 1× Modal B200:

- **Overall F1 (3-seed mean):** `0.4798 ± 0.0114` → **`0.7647 ± 0.0128`** (**`+0.2849`**, `+59.4%` relative)
- **Easy statements F1 (24 statements):** `0.7949` → **`0.8412`** (`+0.0463`)
- **Medium statements F1 (35 statements):** `0.3761` → **`0.7759`** (`+0.3998`, `2.06×`)
- **Hard statements F1 (41 statements):** `0.3839` → **`0.7103`** (`+0.3264`, `+85.0%`)
- **Precision (3-seed mean):** `0.5187` → **`0.8396`** (`+0.3209`)
- **Recall (3-seed mean):** `0.4853` → **`0.7421`** (`+0.2568`)
- **Perfect statement rate (3-seed mean):** `0.27` → **`0.41`** (`+0.14`)

Cross-checks: OpenRouter 3-seed base (`openai/gpt-oss-20b`) scored `0.4680 ± 0.0214` (consistent with Modal vLLM base `0.4798`); Nebius Token Factory `openai/gpt-oss-120b` teacher upper-bound reference scored `0.8805` (seed 42).

## Platforms used

- **Modal (`modal`):** Ran Halo Offline GRPO training on 1× B200 (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, 272 steps, 28.5 min, `ap-WKsJZbXPIzdlodmhoRvGlU`) with Modal Volume v2 checkpoint persistence, and served base + trained LoRA on 1× B200 (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, `ap-uaclGqKnVYF2JFXt4YQ7Yf`) for the 600-request 3-seed evaluation.
- **OpenRouter (`openrouter`):** Sampled 1,800 on-policy `openai/gpt-oss-20b` rollouts (8.85M prompt / 1.33M completion tokens) for the Offline GRPO dataset and ran 300-request 3-seed baseline verification (1.53M prompt / 202k completion tokens).
- **Nebius Token Factory (`nebius`):** Sampled 600 `openai/gpt-oss-120b` same-family Harmony teacher contrast rollouts (2.95M prompt / 881k completion tokens; mean F1 `0.8791`) and ran the 100-statement teacher upper-bound reference eval (509k prompt / 150k completion tokens).
- **Firecrawl (`firecrawl`):** Grounded the 8 spend-policy rules via Firecrawl v2 search & markdown scraping against IRS Pub 463 ($75 receipt threshold), Visa/Mastercard restricted MCCs (`5921`, `5933`, `7273`, `7995`), and corporate T&E audit controls (9 documents in `expense_audit/data/firecrawl_policy_grounding.json`).

## How to reproduce

```bash
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py \
    expense_audit/integrations/halo/offline-grpo-gptoss-20b-expense-audit.yaml \
    --report_to=none
```

Requires **1× B200 GPU** (~28.5 minutes on Halo `blackwell-1.3.0`). Self-contained 3-seed evaluation (no pre-started server, no API keys, no extra packages; generates the exact 100-statement held-out split deterministically from stdlib `fraudrl`):

```bash
# Trained LoRA adapter (auto-detects adapter_config.json):
python3 expense_audit/scripts/run_judge_eval.py --model prasanna513/gpt-oss-20b-expense-audit-grpo --seeds 42,43,44 --temperature 0.6 --max-tokens 4096 --reasoning-effort low
# Base model:
python3 expense_audit/scripts/run_judge_eval.py --model unsloth/gpt-oss-20b-BF16 --seeds 42,43,44 --temperature 0.6 --max-tokens 4096 --reasoning-effort low
```

To run training and eval via Modal:

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach expense_audit/integrations/halo/modal_train.py::train_offline_grpo
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach expense_audit/integrations/halo/modal_eval.py::eval_vllm_3seed
```

## What it builds on

- `https://github.com/ratnapukiran/fraudRL` (team expense statement audit environment & deterministic grader, integrated under `expense_audit/`)
- `https://huggingface.co/unsloth/gpt-oss-20b-BF16` (BF16 mirror of `openai/gpt-oss-20b`)

## Limits

Because each training group mixes 2 `openai/gpt-oss-120b` completions alongside 6 `openai/gpt-oss-20b` completions, `v1` is **teacher-assisted Offline GRPO** (closer to off-policy preference distillation from a stronger model than pure self-play RL); a 20B-only ablation (`v2-grpo-r32-ep2-selfonly`) is planned to isolate how much of the `+0.2849` F1 gain comes from 20B's own attempts versus the 120B contrast attempts. Trained and evaluated at `reasoning_effort=low` with `max_tokens=4096` on full-context statements (up to 30 transactions). Cross-referencing rules (`SPLIT_PURCHASE` and `VENDOR_EMPLOYEE_ACCOUNT`) still account for most remaining misses (~45 and ~33 misses per 100-statement seed vs. ~62 and ~50 for base), and 2–6% of trained replies truncate at 4,096 tokens on the longest hard statements.

## Acknowledgment

- Rules read and accepted by: `@prasanna513`, 2026-12-07
- Rules read and accepted by: `@ratnapukiran`, 2026-12-13
- Rules read and accepted by: `@NarangAnkit`, 2026-12-13
- Rules read and accepted by: `@SrimanRatnapu`, 2026-12-13
