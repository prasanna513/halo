# Handoff: first Halo training run on the statement audit

Written 7 December 2026 for whoever runs the Halo loop. Nothing here has been run on a GPU yet.

In this repo the project lives in `expense_audit/`, copied from `ratnapukiran/fraudRL` (branch
`claude/pensive-fermi-mcxsjk`) without its git history. Where a command below says `<fraudrl>`, use the path to
`expense_audit/`. New work goes here, on a branch from `competition`, not in the public fraudRL repo.

## Goal

One result trained with Halo on the full-context statement audit: base model and trained model scored by the
same command on the same held-out statements. Submissions close 13 December.

## Where things stand

- **Task and data:** `fraudrl/statement.py` builds statements; `fraudrl/grader.py` scores them (F1 over findings).
- **Halo environments:** `fraudrl_halo.py` registers `fraudrl_statement` (whole statement in the prompt, no tools)
  and `fraudrl_statement_agent` (six tools). CPU tests pass against Halo `main` at 1.3.0. Not yet checked against
  Halo's `competition` branch.
- **Draft config:** `fraudrl-statement-gptoss-20b-lora.yaml`. Its header has the server and trainer commands.
- **Probe results:** `runs/probe/summary.json`. Base scores on 60 test statements:

  | Model and setting | F1 | Tokens per statement |
  |---|---:|---:|
  | gpt-oss-20b, low reasoning | 0.384 | 475 |
  | Ministral 8B | 0.654 | 3,678 |
  | Ministral 14B | 0.716 | 2,526 |
  | Muse Glimmer 30B, no token limit (earlier run) | 0.992 | 3,642 |

- **Earlier RL result:** Muse Glimmer 30B on Fireworks, 11 steps. It does not count for the competition because
  it was not trained with Halo.

## Which model first

Start with **gpt-oss-20b**, not Muse Glimmer.

- Halo ships validated recipes for this kind of training on gpt-oss, and its docs name the gpt-oss LoRA recipe as
  the one to start from.
- Halo's own notes say this kind of training on Muse Glimmer is **not validated**: its recipe scored every
  episode 0 in a two-step trial, and it is a full fine-tune on four trainer GPUs.
- Ministral 3 is supported, but Halo ships no example of this kind for it.
- Nemotron 3.5 Lightning and Inkling cannot be used: Halo refuses them for this kind of training.

## Machine

- Two GPUs on one machine: one trainer, one model server. Docker Compose must work, with host networking.
- Blackwell (B200) for gpt-oss. On H100 or H200, pass `--attn_implementation=eager`; it uses much more memory.
- Modal has no recipe for this (the server needs its own container). NVIDIA Brev VMs are the likely place.

## Steps

1. **Prove the machine with Halo's own example.** Run `examples/grpo/environmental/environmental-grpo-template.yaml`
   (Qwen3-4B, `react_math`) for two steps with `--max_steps=2 --report_to=none`. This checks the server, the
   trainer and weight sync with nothing of ours involved.
2. **Check our adapter on the `competition` branch.**
   `PYTHONPATH=<fraudrl>/integrations/halo:<fraudrl> python -m pytest <fraudrl>/integrations/halo -q`
3. **Build data.** `python integrations/halo/build_dataset.py --out data/halo --train 2000 --test 200`
4. **Two-step smoke run of the draft config** on 16 rows, logging off. Expect problems here: chat template,
   server flags, the two-turn no-tool episode, memory on long statements.
5. **Base-model eval through Halo** with `eval_fraudrl.py`. It should land near the probe's 0.384. A large
   difference means the reasoning level or template differs from the probe.
6. **Real run:** 60 steps. Then try learning rates 3e-6, 1e-5 and 3e-5 side by side if machines allow.
7. **Final eval** on `data/halo/full/test.jsonl`, base and trained, three seeds.

## What to watch during training

- `reward/objective` on the held-out rows, split by difficulty.
- `outcome/precision` and `outcome/recall`. The base model under-reports, so recall should rise first.
- The share of groups dropped because all eight attempts scored the same.
- Tokens per reply. A fall with flat reward is fine; a fall with falling recall is the model cutting corners.
- Recall on `SPLIT_PURCHASE` and `VENDOR_EMPLOYEE_ACCOUNT`, where every model loses most points.

## Values in the draft config that are guesses

Learning rate 1e-5, LoRA rank 16 on attention only, 60 steps, 4 statements x 8 attempts per step. The stability
settings are copied unchanged from Halo's gpt-oss recipe.

## Fallback

If live training is not working after about a day, switch to Halo's offline method
(`examples/grpo/offline/gptoss/offline-grpo-gptoss-20b-gsm8k.yaml`): collect scored attempts with
`scripts/probe_statement.py --samples 8 --temperature 1.0`, write them in Halo's offline format, and train in one
job. That runs in a single container, Modal included.

## For the submission

- The work has to end up in the team's `halo-private` repo on a branch from `competition`, and then in the public
  fork. Only that is judged.
- Keep the trajectories (`save_completions: true`), the config, the seed and the exact command.
- Competition rules, saved copies: `docs/competition/`.
