# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-14B-Reasoning-2512`
- Best-use tracks: `nebius`
- Team lead: `@prasanna513`
- **Collaborators:** Prasanna (`@prasanna513`, X: `@prasanna513`), Ankit (`@NarangAnkit`), Kiran (`@ratnapukiran`, X: `@ratnapukiran`), Sriman (`@SrimanRatnapu`)
- Branch of the public fork that holds the final code: `tender-gym-mistral`

## What changed and why

We integrated Verran Tender Gym (`tender_gym/`) into Halo 1.3.1 (`f46dfdbb`) with clean-checkout, model-agnostic evaluation (`tender_gym/eval_model.sh`, `tender_gym/model_profile.py`, zero-extra-dependency `tender_gym/local_openai_server.py` fallback, and optional `dotenv` imports) and post-trained **`mistralai/Ministral-3-14B-Reasoning-2512`** (14B BF16, native `[THINK]` reasoning and `[TOOL_CALLS]`) on Hugging Face Jobs in two stages:

1. **Stage 1 — Supervised Warm Start (`tender_gym/halo_configs/runs/ministral3_14b_sft.yaml`):** 5 epochs (180 steps) of language-model-only LoRA SFT (`r=64`, `alpha=128`, skipping Pixtral vision tower and projector) on 301 graded-correct multi-turn SQL investigations by `Qwen/Qwen3.8-27B` (Nebius Token Factory, `narangankit86/verran-tender-gym-data`), using Halo's automatic `InjectedBlock` detection over Mistral's `</s>[TOOL_RESULTS]...[/TOOL_RESULTS]` turns. Loss fell `0.8120 -> 0.3289` and lifted held-out test F2 from `0.0907` to `0.553` (seed 1).
2. **Stage 2 — Environmental GRPO (`tender_gym/halo_configs/runs/ministral3_14b_rl.yaml`):** 24 steps (`6 tasks x 8 tries = 1,152` multi-turn SQL rollouts) of online Environmental GRPO from the merged SFT checkpoint over a 2× H200 HF Jobs network group pairing `SGLang 0.5.22` (`0.000 nats` weight-sync parity, full 65k context matching Ministral-3's `16,384` Llama-4 query scale) with Halo 1.3.1, DAPO loss, batch reward scaling, and the `evidence-3.4` asymmetric cost matrix (missed fraud costs ~5× a false alarm, judged via Nebius `Qwen/Qwen3.8-27B`). Environmental GRPO added another `+0.104` F2 on top of SFT while cutting false alarms from `32.7%` to `26.9%` and flipping mean grade positive.

## Result

3-seed held-out evaluation (`seeds 1, 2, 3`, 64 tasks × 4 tries/seed across 12 disjoint test worlds `1001–1012`, `temperature=1.0`, `top_p=1.0`, `max_tokens=8192/turn`, 12 tool calls, served on 1× H200 via Halo vLLM 0.32.0-1.3.1 alongside open-weights `Qwen/Qwen3.8-27B-FP8` judge with thinking off):

- **Headline F2 (21.7% natural fraud mix):** **`0.0907` → `0.6573`** (`+0.5666`, **`7.25×`**; per seed: base `0.079 / 0.068 / 0.125`, RL `0.647 / 0.660 / 0.665`; Stage 1 SFT seed 1: `0.553`)
- **F2 at 5% fraud:** `0.0426` → **`0.3817`** (`8.96×`) | **F2 at 1% fraud:** `0.0113` → **`0.1201`** (`10.63×`)
- **F1:** `0.0783` → **`0.5527`** (`7.06×`) | **Precision:** `0.0637` → **`0.4370`** (`6.86×`) | **Recall:** `10.1%` → **`75.3%`** (`7.43×`)
- **False-alarm rate (lower is better):** `40.9%` → **`26.9%`** (`-14.0 pts`)
- **Mean grade (`-3` to `+1`):** `-0.6063` → **`+0.0153`** (all 3 seeds net-positive: `+0.021 / +0.003 / +0.022`)
- **Credited recall by scheme (3-seed pooled):** cover bids `3.5% (5/144)` → **`62.8% (86/137)`**; split purchases `17.4% (23/132)` → **`88.5% (115/130)`**

## How to reproduce

```bash
bash tender_gym/eval_model.sh prasanna513/ministral-3-14b-tender-gym-grpo
```

Runs on 1× H200 (~42 minutes per seed) with no API keys: deterministically rebuilds the 12 test worlds (`seeds 1001–1012`), serves `Qwen/Qwen3.8-27B-FP8` and the target model via vLLM (or `tender_gym/local_openai_server.py` fallback when `vllm` is absent), and scores via Halo's `eval_env.py`. Training configs: `tender_gym/halo_configs/runs/ministral3_14b_sft.yaml` → `merge_peft_adapters.py` → `tender_gym/halo_configs/runs/ministral3_14b_rl.yaml` (orchestrated on HF Jobs by `tender_gym/hf_jobs.py`).

## What it builds on

- `mistralai/Ministral-3-14B-Reasoning-2512` (base model)
- Verran Tender Gym (`https://github.com/NarangAnkit/verran-tender-gym`) and `narangankit86/verran-tender-gym-data`
- `Qwen/Qwen3.8-27B-FP8` (open-weights Apache-2.0 judge) and Halo 1.3.1

## Limits

Synthetic public-tender worlds covering two scored schemes (cover bids and split purchases); ~26.9% of clean-world trials still raise a finding (findings are leads for human auditors, not final verdicts); ~5–6% of vLLM eval trials hit empty-assistant-turn 400s from Ministral-3's strict chat template (RL under SGLang had 0% invalid episodes); evidence verification uses an open LLM judge while party precision/recall/value and false-alarm classification are deterministic code.

## Acknowledgment

- Rules read and accepted by: `@prasanna513`, 2026-12-12
- Rules read and accepted by: `@ratnapukiran`, 2026-12-13
- Rules read and accepted by: `@NarangAnkit`, 2026-12-13
- Rules read and accepted by: `@SrimanRatnapu`, 2026-12-13
