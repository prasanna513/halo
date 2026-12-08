# Experiment Registry (`ft-gpt-oss` — Expense Statement Audit)

| Run ID | Base Model | Method | Train Dataset (HF Tag) | Model Checkpoint (HF Tag / SHA) | Modal App ID (Train / Eval) | Train Runtime | Held-out 3-Seed F1 (Base → Trained) | Notes |
|---|---|---|---|---|---|---|---|---|
| `v1-grpo-r32-ep2` | `openai/gpt-oss-20b` (`unsloth/gpt-oss-20b-BF16`) | Halo Offline GRPO (LoRA `r=32`, FA4, live sinks, `kl_beta=0.05`) | `prasanna513/expense-audit-offline-grpo@v1-300x8` (287 groups / 2,295 completions) | `prasanna513/gpt-oss-20b-expense-audit-grpo@v1-grpo-r32-ep2` (`ae626d62337e`) | `ap-WKsJZbXPIzdlodmhoRvGlU` / `ap-uaclGqKnVYF2JFXt4YQ7Yf` | 28m 30s (1× B200, 272 steps) | **`0.4798 ± 0.0114` → `0.7647 ± 0.0128` (`+0.2849`, +59.4% rel.)** | Easy `0.7949→0.8412`, Medium `0.3761→0.7759`, Hard `0.3839→0.7103`; Precision `0.5187→0.8396`, Recall `0.4853→0.7421`, Perfect `27%→41%` (`expense_audit/runs/v1-grpo-r32-ep2/`) |
