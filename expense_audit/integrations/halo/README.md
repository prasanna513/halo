# fraudrl on Halo

Halo environments for the statement audit, for async GRPO with environments in
[Halo](https://github.com/whitecircle/halo). Written against Halo `main` at the 1.3.0 release
(commit `8e4bb8f`).

| `environment_type` | What the policy sees | Tools | Default `max_turns` |
|---|---|---|---|
| `fraudrl_statement_agent` | The statement header: employee, period, number of transactions | `list_transactions`, `get_receipts`, `get_approvals`, `get_vendors`, `get_employee_directory`, `get_prior_transactions` | 12 |
| `fraudrl_statement` | The whole statement | none | 2 |

- **Ending an episode:** the policy replies without a tool call.
- **Grading:** F1 over `(txn_id, flag)` findings against the reference, in [0, 1], logged as
  `reward/objective`. An unfinished or unparseable episode scores 0.
- **Extra metrics:** `outcome/precision`, `outcome/recall`, `outcome/perfect` and `outcome/gold_findings`.
  With `difficulty` in `context_fields`, the `episode/*` metrics are split by difficulty.

## Files

| File | Purpose |
|---|---|
| `fraudrl_halo.py` | The environments and `register()` |
| `train_fraudrl.py` | Launch in place of `scripts/training/grpo/environmental.py`; registers both names first |
| `eval_fraudrl.py` | Halo's `eval_env.py` with both names registered |
| `build_dataset.py` | Writes `data/halo/{agent,full}/{train,test}.jsonl` |
| `fraudrl-agent-inkling2-mini-lora.yaml` | A starting config for Inkling 2 Mini, LoRA on one GPU. **Not yet run on GPUs** |
| `fraudrl-statement-gptoss-20b-lora.yaml` | A draft config for gpt-oss-20b at low reasoning on the full-context audit, LoRA, one trainer GPU and one vLLM server. **Not yet run on GPUs** |
| `test_fraudrl_halo.py` | CPU tests against Halo's real environment classes |

## Run

```bash
pip install -e <fraudrl checkout>            # in the Halo image; fraudrl itself is stdlib-only
export PYTHONPATH=<fraudrl>/integrations/halo:$PYTHONPATH
python <fraudrl>/integrations/halo/build_dataset.py --out data/halo --train 2000 --test 200
PYTHONPATH=$PYTHONPATH:<fraudrl> python -m pytest <fraudrl>/integrations/halo -q       # CPU, a few seconds
torchrun --nproc_per_node=1 <fraudrl>/integrations/halo/train_fraudrl.py \
    <fraudrl>/integrations/halo/fraudrl-agent-inkling2-mini-lora.yaml
```

Ray actors receive the registered factory from the training process. They must still import
`fraudrl_halo` and `fraudrl`, so install both on every node.

## Baselines

These numbers come from `scripts/eval_agent_openai.py` (the same tools and grader, driven over an
OpenAI-compatible API) against Fireworks serverless. Each is 30 test statements, at temperature 0,
with 12 turns and 16k tokens per turn:

| Model | F1 | Easy | Medium | Hard | Unparseable | Tokens per episode |
|---|---:|---:|---:|---:|---:|---:|
| Inkling 2 Mini | 0.892 | 0.988 | 0.864 | 0.800 | 3/30 | ~10.1k |
| Nemotron Lightning 3.5 30B-A3B | 0.067 | 0.167 | 0.000 | 0.000 | 28/30 | ~20.5k |

Nemotron makes the tool calls but then reasons until it hits the token cap without writing its
answer. Inkling 2 Mini mostly solves the task, but slips on hard statements and spends about 10k
tokens.
