# Run Versioning & Artifact Preservation Plan (`halo-private`)

To ensure no training weights, datasets, training curves, or evaluation results are ever lost or overwritten across multiple experiments (`v1`, `v2`, ...), every run follows this convention.

## 1. Run ID Convention

Every experiment gets a unique, immutable `<run_id>` describing method, LoRA rank, and epochs (or key change), e.g.:
- `v1-grpo-r32-ep2`
- `v2-grpo-r64-ep3`

## 2. Where Each Artifact Lives

| Artifact | Location | Versioning Mechanism |
|---|---|---|
| **Code, YAML configs, small JSON metrics & eval summaries** | Git (`prasanna513/halo-private`, branch `work`) under `expense_audit/runs/<run_id>/` | Git commits + `expense_audit/runs/REGISTRY.md` |
| **Trained model weights / LoRA adapters** | Hugging Face Hub (`prasanna513/gpt-oss-20b-expense-audit-grpo`) | Git tag `@<run_id>` created on every upload (`HfApi.create_tag`); `main` points to the best run |
| **Training & held-out eval datasets** | Hugging Face Hub (`prasanna513/expense-audit-offline-grpo`, `prasanna513/expense-audit-eval`) | Git tag `@v1-300x8`, `@v1-100-heldout`, etc. |
| **Raw Modal checkpoints & full eval traces** | Modal Volume v2 (`halo-runs`) | Isolated directories `/mnt/halo/checkpoints/<run_id>/` and `/mnt/halo/eval_reports/<run_id>/` |

## 3. Per-Run Directory in Git (`expense_audit/runs/<run_id>/`)

Each run saves lightweight, reproducible artifacts (never large `.safetensors` weights or `.env` secrets):
- `config.yaml` — exact Halo config snapshot used for the run
- `train_metrics.json` — parsed step-by-step loss, `positive/logps_mean`, `negative/logps_mean`, KL, runtime, Modal app ID, and HF repo/tag/SHA
- `eval_vllm_3seed.json` — apples-to-apples 3-seed (`42, 43, 44`) base vs. trained evaluation summary on the held-out eval split

## 4. Rules for Launching Any New Run (`v2`, `v3`, ...)

1. Always pass `--run-id <new_run_id>` to `modal_train.py` and `modal_eval.py` so Modal Volume paths never collide with earlier runs.
2. Tag the Hugging Face model repo with `<new_run_id>` immediately after upload. If a new run scores lower than an earlier run, revert `main` on HF Hub or reference the winning tag directly.
3. Append a row to `expense_audit/runs/REGISTRY.md` with the 3-seed base vs. trained F1, precision, recall, and perfect rate.
