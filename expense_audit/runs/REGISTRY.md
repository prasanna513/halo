# Experiment Registry (`ft-gpt-oss` — Expense Statement Audit)

| Run ID | Base Model | Method | Train Dataset (HF Tag) | Model Checkpoint (HF Tag / SHA) | Modal App ID | Train Runtime | Held-out 3-Seed F1 (Base → Trained) | Notes |
|---|---|---|---|---|---|---|---|---|
| `v1-grpo-r32-ep2` | `openai/gpt-oss-20b` (`unsloth/gpt-oss-20b-BF16`) | Halo Offline GRPO (LoRA `r=32`, FA4, live sinks, `kl_beta=0.05`) | `prasanna513/expense-audit-offline-grpo@v1-300x8` (287 groups / 2,295 completions) | `prasanna513/gpt-oss-20b-expense-audit-grpo@v1-grpo-r32-ep2` (`ae626d62337e`) | `ap-WKsJZbXPIzdlodmhoRvGlU` | 28m 30s (1× B200, 272 steps) | *eval running on Modal vLLM* (OpenRouter base: `0.4680 ± 0.0214`) | `expense_audit/runs/v1-grpo-r32-ep2/` |
