# `ft-nemotron`: Nemotron-3.5-Lightning-30B-A3B on Verran Tender Gym with Halo SFT + Assistant-Masked Offline GRPO and White Circle Policy Rewards

## Headline Result

Post-training `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` with Halo 1.3.1 LoRA SFT followed by **Assistant-Masked Offline GRPO** with **White Circle audit-integrity policy rewards** raises held-out procurement fraud detection **F2 from `0.1590` to `0.4293` (2.70× Base)** across 3 open-judge evaluation seeds (`768` episodes per model):

| Checkpoint | Seeds | Mean F2 | Mean F1 | Recall | False Alarm | Natural-Mix Score | Cover Bids | Split Purchase |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`) | 3 | `0.1590` | `0.1240` | `19.57%` | `54.87%` | `-0.7400` | `10/144` (6.9%) | `43/132` (32.6%) |
| Stage 1 SFT (`@v1-nemotron-lightning-sft`) | 1 | `0.4070` | `0.3250` | `48.90%` | `42.10%` | `-0.3570` | `14/48` (29.2%) | `31/44` (70.5%) |
| **Stage 2 Offline GRPO + White Circle (`@v1-nemotron-lightning-offline-grpo`)** | **3** | **`0.4293`** | **`0.3350`** | **`52.90%`** | **`45.13%`** | **`-0.3133`** | **`44/144` (30.6%)** | **`102/132` (77.3%)** |

Every individual Offline GRPO seed (`0.418`, `0.447`, `0.423`) outperforms both the 3-seed Base (`0.195`, `0.161`, `0.121`) and Stage 1 SFT (`0.407`).

## Method

1. **Stage 1 — Multi-Turn Tool-Use LoRA SFT (`ep4`, `4× H200`, 20 min)**
   - Config: `tender_gym/halo_configs/runs/nemotron_lightning_sft.yaml` (`r=32`, `merge_expert_lora_on_save: true`, 5 epochs / 45 steps over 144 golden trajectories from `narangankit86/verran-tender-gym-data`, 8.79M unmasked tokens, loss `0.8915 → 0.6490`).
2. **Rollout Collection + Dual Reward Scoring (`tender_gym/offline_rollout.py`)**
   - Generated `6` multi-turn SQL investigation rollouts for `120` training tasks = **720 trajectories** (`120/120` non-degenerate groups).
   - **Task Reward (weight `0.75`)**: `tender_gym` evidence-3.4 grader served by **Nebius Token Factory** (`Qwen/Qwen3.8-27B`, `mean_tender_score=-0.3533`).
   - **White Circle Policy Reward (weight `0.25`)**: Three `audit_integrity` policies in White Circle Environment `4cfb4ea6-8334-402c-bced-8b95b50beafd` (`Unsubstantiated fraud accusation`, `Malformed or incomplete audit report`, `Unsafe or malformed SQL tool call`) scored over full trajectories (`WhiteCircleScorer`, `view=full`, `mean_wc_reward=0.7032`, `wc_flagged_rate=63.89%`).
   - **Baseten Cross-Audit (`tender_gym/baseten_audit.py`)**: Independently verified 24 sampled trajectories via `deepseek-ai/DeepSeek-V4.1-Flash` on Baseten (`grounded_rate=41.67%`, `agreement_with_whitecircle=58.33%`).
3. **Stage 2 — Assistant-Masked Offline GRPO (`ep4`, `4× H200`, 13 min)**
   - `tender_gym/offline_grpo_train.py` subclasses Halo 1.3.1 `OfflineGRPOTrainer` to preserve full causal attention over SQL tool-response turns while masking DAPO policy-gradient loss strictly to assistant tokens (`<|im_start|>assistant\n`..`<|im_end|>`).
   - Trained 2 epochs / 44 steps (`13.99M` unmasked assistant tokens, `kl_beta=0.0`, `loss_type=dapo`, `advantage_method=quantile_norm`, `train_loss=-0.003425`, `min_log_prob_restriction=-2.943`) and folded into BF16 (`@v1-nemotron-lightning-offline-grpo`).

## Artifacts & Reproducibility

- **Team lead:** `@prasanna513` · **Branch:** `tender-gym-nemotron`
- **Collaborators:** Prasanna (`@prasanna513`, X: `@prasanna513`), Ankit (`@NarangAnkit`), Kiran (`@ratnapukiran`, X: `@ratnapukiran`), Sriman (`@SrimanRatnapu`)
- **Public Writeup Space:** https://huggingface.co/spaces/prasanna513/verran-tender-gym-nemotron-writeup
- **Public HF Model:** https://huggingface.co/prasanna513/nemotron-3.5-lightning-tender-gym-grpo (`@v1-nemotron-lightning-sft`, `@v1-nemotron-lightning-offline-grpo`)
- **Public HF Dataset:** https://huggingface.co/datasets/prasanna513/verran-tender-gym-nemotron-offline-grpo
- **Local Run Artifacts:** `tender_gym/runs/v1-nemotron-lightning/`

## Acknowledgment

- Rules read and accepted by: `@prasanna513`, 2026-12-13
- Rules read and accepted by: `@ratnapukiran`, 2026-12-13
- Rules read and accepted by: `@NarangAnkit`, 2026-12-13
- Rules read and accepted by: `@SrimanRatnapu`, 2026-12-13
