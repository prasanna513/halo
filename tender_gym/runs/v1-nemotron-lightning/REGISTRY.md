# Run Registry — `v1-nemotron-lightning`

- **Track**: `ft-nemotron` (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`)
- **Branch**: `tender-gym-nemotron` (branched from `halo/competition` `b9da225f323f6deb8153d9db6b7fc401abca8b73`)
- **Private HF Model Repo**: `prasanna513/nemotron-3.5-lightning-tender-gym-grpo`
  - Stage 1 SFT tag: `v1-nemotron-lightning-sft`
  - Stage 2 Offline GRPO tag: `v1-nemotron-lightning-offline-grpo`
- **Private HF Dataset Repo**: `prasanna513/verran-tender-gym-nemotron-offline-grpo`
- **White Circle Environment**: `4cfb4ea6-8334-402c-bced-8b95b50beafd` (`region: us`, condition `halo-grpo`)
  - `Unsubstantiated fraud accusation`: `041a114d-cdeb-4df8-9ebd-3a09a10f584d`
  - `Malformed or incomplete audit report`: `1db33434-895c-4072-9141-fec5f7c6a112`
  - `Unsafe or malformed SQL tool call`: `dce55bd3-eff2-4e78-a2eb-f9e231294b1e`

## Pipeline Summary

| Stage | Compute | Config / Script | Key Metrics |
|---|---|---|---|
| **Stage 1: LoRA SFT** | Modal `4× H200` (`ep4`, 20 min) | `tender_gym/halo_configs/runs/nemotron_lightning_sft.yaml` | 5 ep / 45 steps, 8.79M unmasked tokens, loss `0.8915 → 0.6490`, folded BF16 (`@v1-nemotron-lightning-sft`) |
| **Rollouts + Dual Scoring** | Modal `2× H200` + Nebius `Qwen/Qwen3.8-27B` + White Circle | `tender_gym/offline_rollout.py` | 120/120 non-degenerate groups (720 trajectories), `mean_tender_score=-0.3533`, `mean_wc_reward=0.7032`, `wc_flagged_rate=63.89%` |
| **Baseten Cross-Audit** | Baseten `deepseek-ai/DeepSeek-V4.1-Flash` | `tender_gym/baseten_audit.py` | 24 sampled trajectories audited (`grounded_rate=41.67%`, `agreement_with_whitecircle=58.33%`) |
| **Stage 2: Offline GRPO** | Modal `4× H200` (`ep4`, 13 min) | `tender_gym/offline_grpo_train.py` + `nemotron_lightning_offline_grpo.yaml` | 2 ep / 44 steps, 13.99M unmasked assistant tokens, `train_loss=-0.003425`, `min_log_prob_restriction=-2.943`, folded BF16 (`@v1-nemotron-lightning-offline-grpo`) |

## Open-Judge Evaluation (`Qwen/Qwen3.8-27B-FP8`, 64 held-out test tasks × 4 tries = 256 episodes/seed)

| Model | Seeds | F2 (mean) | F1 (mean) | Recall | False Alarm | Natural-Mix Score | Cover Bids | Split Purchase |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base** (`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`) | 3 (Modal `2× H200`) | **0.1590** | 0.1240 | 19.57% | 54.87% | -0.7400 | 10/144 (6.9%) | 43/132 (32.6%) |
| **Stage 1 SFT** (`@v1-nemotron-lightning-sft`) | 1 (Modal `2× H200`) | **0.4070** | 0.3250 | 48.90% | 42.10% | -0.3570 | 14/48 (29.2%) | 31/44 (70.5%) |
| **Stage 2 Offline GRPO + WC** (`@v1-nemotron-lightning-offline-grpo`) | 3 (HF Jobs `h200x2`) | **0.4293** | 0.3350 | 52.90% | 45.13% | -0.3133 | 44/144 (30.6%) | 102/132 (77.3%) |

### Per-Seed Breakdown (Stage 2 Offline GRPO + White Circle)
- **Seed 1**: `F2=0.418, F1=0.336, recall=0.500, fa=0.409, score=-0.306` (`cover 16/48, split 30/44, fa 67/164`)
- **Seed 2**: `F2=0.447, F1=0.340, recall=0.565, fa=0.488, score=-0.327` (`cover 15/48, split 38/44, fa 80/164`)
- **Seed 3**: `F2=0.423, F1=0.329, recall=0.522, fa=0.457, score=-0.307` (`cover 13/48, split 34/44, fa 75/164`)
