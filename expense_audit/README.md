# fraudRL

A verifiable reinforcement-learning environment for **business spend fraud review**, and a small RL
run that shows a model getting better at it.

**Result:** 35 minutes of GRPO (11 steps, LoRA rank 16) on Muse Glimmer 30B taught it to audit a
monthly card statement within a 2,048-token budget. Under that budget, held-out F1 went from
**0.05 to 0.954**. The trained model uses **5.3× fewer tokens** than the base model given no budget
(686 vs 3,642 per statement) and keeps 96% of its F1 (0.954 vs 0.992).
[Project page](https://ratnapukiran.github.io/fraudRL/) · [results](#rl-results).

**Runs on [Halo](https://github.com/whitecircle/halo):** the audit ships as two Halo async-GRPO
environments in [`integrations/halo/`](integrations/halo):

- `fraudrl_statement_agent`: multi-turn native tool use over 6 tools.
- `fraudrl_statement`: the whole statement in one prompt.

They come with train and eval launchers, a dataset builder, CPU tests against Halo's own environment
classes, and a starting config for Inkling 2 Mini LoRA.

A corporate card or expense transaction arrives with its context: the employee and their approval
limit, the receipt, the vendor master record, an employee directory with payout accounts, and the
employee's recent transactions. The model applies a written spend policy and answers with a decision
and the fraud flags that apply. The reward is computed by code, exactly. No LLM judge is involved.

The core package uses only the Python standard library.

## The task

| Flag | Fires when | Decision |
|---|---|---|
| `DUPLICATE_RECEIPT` | the receipt ID matches one in the employee's history (ignoring case, spaces and hyphens) | REJECT |
| `BLOCKED_MERCHANT` | the MCC is liquor, pawn, dating or gambling (judged by MCC, not by name) | REJECT |
| `VENDOR_EMPLOYEE_ACCOUNT` | the vendor's payout account equals an employee's (a possible shell vendor) | REJECT |
| `SPLIT_PURCHASE` | same-merchant spend within 3 days, including this one, exceeds the approval limit | REVIEW |
| `MISSING_RECEIPT` | no receipt and amount over $75 | REVIEW |
| `AMOUNT_MISMATCH` | claimed amount exceeds the receipt total | REVIEW |
| `MEAL_CAP_EXCEEDED` | meals over $75 per attendee | REVIEW |
| `SELF_APPROVAL` | approver ID equals the submitter's ID | REVIEW |

The decision is REJECT if any REJECT flag applies, otherwise REVIEW if any flag applies, otherwise
APPROVE. The full policy the model reads is in [`fraudrl/policy.py`](fraudrl/policy.py).

**Reward** = 0.5 × decision correct + 0.4 × flag F1 + 0.1 × valid flag names. It is **0** for
unparseable output, and **0** for approving a transaction that should be rejected.

## How ground truth is made

1. **Build a clean case**: people, a merchant and category, an amount, a receipt, a vendor record and
   a transaction history.
2. **Inject 0–3 fraud patterns** at known places. Difficulty sets the count: easy 0–1, medium 0–2,
   hard 0–3.
3. **Add decoys**: look-alikes that a careless reviewer flags but the policy allows.
   - a recurring subscription charge with the same merchant and amount but a new receipt
   - same-merchant spend inside the window but under the limit, or over the limit but outside the window
   - an under-claim against the receipt
   - a small purchase without a receipt
   - a meal at exactly $75.00 per head, or a large group meal
   - a hotel called "Golden Casino Resort"
   - an approver with the same first name and a transposed employee ID
   - a vendor account that shares its last four digits with an employee's
4. **Re-derive the answer from the documents alone.** The reference solver never reads the injected
   labels. The tests require it to reproduce them on 3,000 cases and require every flag and decoy to
   occur.

Scripted policies on 1,000 test cases (`python -m fraudrl baselines`):

| Policy | All | Easy | Medium | Hard |
|---|---:|---:|---:|---:|
| approve everything | 0.287 | 0.448 | 0.282 | 0.144 |
| review everything | 0.386 | 0.440 | 0.393 | 0.328 |
| flag everything | 0.380 | 0.271 | 0.370 | 0.492 |
| naive face-value rules engine | 0.630 | 0.655 | 0.597 | 0.647 |
| reference solver | 1.000 | 1.000 | 1.000 | 1.000 |

The naive rules engine matches strings exactly, compares names instead of IDs, ignores attendees and
the split window, and trips on merchant names. It loses over a third of the reward.

## Quickstart

```bash
pip install -e ".[dev]"
pytest                                   # a few seconds
python -m fraudrl show --seed 7          # one dataset row
python -m fraudrl build --train 2000 --validation 200 --test 300 --out data
python -m fraudrl baselines --n 1000
```

Rows have chat `messages` (system policy + user case), `answer` (the reference decision and flags),
`ground_truth` (the same answer as a JSON string) and `meta` (seed, difficulty, injected patterns,
decoys). Splits come from disjoint seed ranges, and the same seed always gives the same case.

```python
from fraudrl import score
reward = score(completion_text, row["answer"])   # float in [0, 1]
```

Evaluate any OpenAI-compatible endpoint:

```bash
python scripts/eval_openai_compatible.py --data data/test.jsonl --model <model> --limit 100
```

## Statement audit (the task used for RL)

A single transaction turned out to be too easy for a 30B reasoning model: Muse Glimmer 30B scored 0.989
on hard single-transaction cases even at low reasoning strength. The **statement audit** task
(`fraudrl/statement.py`) raises the bar:

- **One statement:** a month of an employee's card spend, 8–30 transactions. It comes with
  prior-period transactions, a vendor master, an employee directory and several approvers.
- **History is positional:** every rule is applied to every line, and a line's history is everything
  listed before it. Duplicates and split purchases can therefore sit anywhere on the statement.
- **Answer and reward:** the model lists every `(txn_id, flag)` finding, and the reward is F1 against
  the reference findings. Partial credit is natural, which gives GRPO a graded signal.
- **Decoys:** the same kinds as in the single-transaction task.

```bash
python -m fraudrl build --task statement --train 1000 --validation 100 --test 200 --out data/statement
```

Without a token limit, Muse Glimmer 30B still scores 0.992, but it spends **3,642 tokens per
statement**, nearly all of it hidden reasoning. That cost is what the RL run targets.

## RL results

**Setup.** GRPO on [Fireworks Serverless Training](https://docs.fireworks.ai/fine-tuning/training-api/serverless)
([`scripts/train_fireworks_serverless.py`](scripts/train_fireworks_serverless.py), adapted from the
Fireworks cookbook's serverless example):

| Setting | Value |
|---|---|
| Model | Muse Glimmer 30B, low reasoning strength |
| Adapter | LoRA rank 16 |
| Learning rate | 1e-4 |
| Sampling | 4 statements × 8 completions per step, temperature 1.0 |
| Budget | 2,048 tokens; the system prompt states it |
| Reward | F1 over findings; 0 if the reply is cut off before its JSON |
| Data | 80 easy/medium training statements; groups whose 8 rewards were all equal were skipped |
| Result | 11 optimizer steps in 34.5 minutes; cost well under $40 |

**Held-out results on 100 test statements** (all difficulties, temperature 0,
[`scripts/eval_serverless.py`](scripts/eval_serverless.py)):

| Model | Token budget | F1 | Precision | Recall | Perfect | Cut off | Tokens / statement |
|---|---|---:|---:|---:|---:|---:|---:|
| Base | 2,048 | 0.050 | 0.050 | 0.050 | 5% | 95% | 2,037 |
| **RL-trained** | 2,048 | **0.954** | 0.988 | 0.932 | 76% | 0% | **686** |
| Base | none | 0.992 | 0.997 | 0.989 | 94% | 0% | 3,642 |

The trained model generalizes to **hard** statements of 22–30 transactions (F1 0.958), which it never
saw in training.

**During training** (64 held-out statements, evaluated every 5 steps):

| Eval | F1 | Easy | Medium | Hard | Precision | Recall | Cut off |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 0.078 | 0.278 | 0.000 | 0.000 | 0.078 | 0.078 | 92% |
| Step 5 | 0.588 | 0.643 | 0.557 | 0.573 | 0.548 | 0.721 | 0% |
| Step 10 | 0.918 | 0.921 | 0.938 | 0.901 | 0.956 | 0.895 | 0% |
| Step 11 | 0.946 | 0.974 | 0.908 | 0.955 | 0.997 | 0.913 | 0% |

The answer length shows the policy searching for the right amount of reasoning:

| Step | Tokens per completion | Training reward |
|---:|---:|---:|
| 1 | 1,954 | 0.19 |
| 3 | 881 | 0.93 |
| 6 | 134 | 0.76 |
| 9 | 430 | 0.90 |
| 11 | 483 | 0.98 |

By step 6 it had cut reasoning too far and reward dipped. It then recovered to about 480 tokens with
training reward at 0.98.

**What it gave up.** Recall per flag stays at 1.00 for six of the eight flags. Two flags lose recall:

- `SPLIT_PURCHASE` falls from 0.93 to 0.75: it needs date-window sums across lines.
- `VENDOR_EMPLOYEE_ACCOUNT` falls from 1.00 to 0.69: it needs cross-referencing the vendor master
  against the employee directory.

These two flags are the next target, through a longer run, a per-flag reward weight, or a slightly
larger budget.

**The trained model** is the LoRA adapter `accounts/<account>/models/fraudrl-muse-glimmer-b2048` on
Fireworks. Raw evaluation files are in [`runs/eval/`](runs/eval), and the training metrics are in
[`runs/statement_rl/`](runs/statement_rl).

### Reproduce

```bash
git clone https://github.com/fw-ai-external/cookbook && pip install -e cookbook/training
export FIREWORKS_API_KEY=...
python -m fraudrl build --task statement --train 1000 --validation 100 --test 200 --out data/statement
python -c "import json; rows=[json.loads(l) for l in open('data/statement/train.jsonl')]; \
open('data/statement/train_easy_medium.jsonl','w').write(''.join(json.dumps(r)+'\n' for r in rows if r['difficulty']!='hard'))"
python scripts/train_fireworks_serverless.py --run-dir runs/full \
    --train-data data/statement/train_easy_medium.jsonl --eval-data data/statement/test.jsonl \
    --max-rows 80 --prompt-groups-per-step 4 --completions-per-prompt 8 --eval-rows 64 \
    --eval-samples-per-row 1 --evaluation-interval 5 --max-completion-tokens 2048 \
    --max-seq-len 12288 --budget-hint 2048 --reasoning low
python scripts/eval_serverless.py --data data/statement/test.jsonl --limit 100 --reasoning low \
    --budget-hint 2048 --max-tokens 2048 --model-path <final_sampler_snapshot from runs/full/result.json>
```

## Agentic statement audit

[`fraudrl/agent.py`](fraudrl/agent.py) turns the statement audit into a multi-turn tool-use task:

- **Starting point:** the model sees only the employee and the statement period.
- **Tools:** it fetches transactions, receipts, approvals, vendor records, the employee directory and
  prior-period history.
- **Grading:** its final findings are graded by the same F1.
- **Tests:** they check that a model fetching through the tools has every fact the reference solver
  needs.

[`scripts/eval_agent_openai.py`](scripts/eval_agent_openai.py) runs it against any OpenAI-compatible
endpoint with tool calling. [`integrations/halo/`](integrations/halo) registers it, with a full-context
variant, as [Halo](https://github.com/whitecircle/halo) async-GRPO environments.

| Model (Fireworks serverless, 30 test statements) | F1 | Hard | Tokens per episode |
|---|---:|---:|---:|
| Inkling 2 Mini | 0.892 | 0.800 | ~10.1k |
| Nemotron Lightning 3.5 30B-A3B | 0.067 | 0.000 | ~20.5k (rarely finishes its answer) |

## Next

Planned changes:

- **Multi-turn tool use:** the model fetches receipts, vendor records and history itself.
- **Harder statements.**
- **Rewards for the cross-referencing flags** that the budgeted model under-detects.
