# Verran Tender Gym (`ft-mistral`) Experiment Registry

**Base model:** `mistralai/Ministral-3-14B-Reasoning-2512` (14B BF16, `mistral3` over `ministral3`)
**Framework:** Halo 1.3.1 (`halo/competition` `f46dfdbb0bd1217101ed308fd449485d0602d01e`) on Hugging Face Jobs
**HF Model Repo:** `prasanna513/ministral-3-14b-tender-gym-grpo` (tags: `@v1-ministral3-14b-sft`, `@v1-ministral3-14b-rl`)
**HF Training/Eval Dataset:** `narangankit86/verran-tender-gym-data` (301 SFT conversations, 240 RL tasks, 12 disjoint held-out test worlds)

## Results Summary (12 Held-Out Test Worlds, 64 Tasks × 4 Tries, Open `Qwen/Qwen3.8-27B-FP8` Judge)

| Run ID / Stage | HF Tag | Seeds | F2 (21.7%) | F2 @ 5% | F2 @ 1% | F1 | Precision | Recall | False Alarms | Mean Grade | Cover Bids | Split Purchases |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Ministral-3-14B-Reasoning-2512` | — | 1, 2, 3 | `0.0907` | `0.0426` | `0.0113` | `0.0783` | `0.0637` | `10.1%` | `40.9%` | `-0.6063` | `5/144 (3.5%)` | `23/132 (17.4%)` |
| `v1-ministral3-14b-sft` (5 ep LoRA r64) | `@v1-ministral3-14b-sft` | 1 | `0.5530` | — | — | `0.4570` | `0.3530` | `64.4%` | `32.7%` | `-0.1090` | `26/48 (54.2%)` | `32/42 (76.2%)` |
| **`v1-ministral3-14b-rl` (24-step Env GRPO)** | **`@v1-ministral3-14b-rl`** | **1, 2, 3** | **`0.6573`** | **`0.3817`** | **`0.1201`** | **`0.5527`** | **`0.4370`** | **`75.3%`** | **`26.9%`** | **`+0.0153`** | **`86/137 (62.8%)`** | **`115/130 (88.5%)`** |

## HF Jobs Provenance

| Stage | HF Job ID(s) | Hardware | Notes |
|---|---|---|---|
| Base 3-seed eval | `6b1c956e83f78225c49f4a88` / `6b1c956fcc12545d6563a07b` | 1× `h200` + `cpu-upgrade` | `eval_base_3seed.json` |
| Stage 1 SFT (5 epochs, 180 steps) | `6b1c965f83f78225c49f4efd` | 1× `h200` | Loss `0.8120 -> 0.3289`, acc `78.6% -> 88.4%` (`sft_train_metrics.json`) |
| Stage 1 streaming merge + HF upload | `6b1cac6f83f78225c49f8c61`, `6b1cae1883f78225c49f90d8` | `cpu-performance`, `cpu-upgrade` | Tagged `@v1-ministral3-14b-sft` |
| Stage 1 SFT 1-seed eval | `6b1cae00cc12545d6563e43f` / `6b1cae0083f78225c49f9094` | 1× `h200` + `cpu-upgrade` | `eval_sft_seed1.json` |
| Stage 2 Environmental GRPO (24 steps) | `6b1cadef83f78225c49f9053` / `6b1caf5283f78225c49f93f5` | 2× `h200` (SGLang 0.5.22 + Halo 1.3.1) | Weight-sync parity `0.000 nats`; `0%` invalid episodes; tagged `@v1-ministral3-14b-rl` (`rl_train_metrics.json`) |
| Final RL 3-seed eval | `6b1cdc52cc12545d65646178` / `6b1cdc5283f78225c4a011f2` | 1× `h200` + `cpu-upgrade` | `eval_rl_3seed.json` (F2 per seed: `0.647, 0.660, 0.665`) |
