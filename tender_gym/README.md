# Verran Tender Gym

A generator of procurement fraud investigation tasks, and the Halo environment that runs them.

Each seed builds a small public-works agency: its rules, a market of firms with the honest quirks of a real one, and a
year of tenders run in date order. Two or three cases of bid rigging or split purchasing are planted in the year, each
with an answer key written from the world's truth. About ten tasks are cut from each world (a complaint, an alert or a
review, each with a scope), most with nothing to find, as in a real year.

An investigator reads the books through two read-only tools (`run_sql`, `search_text`, at most 12 calls) and reports
findings, or none. The grader scores a report against the key: credit only for the evidence its own queries show, and
a missed fraud costs ten times a false alarm.

## Files

| File | What it does |
|---|---|
| `world.py`, `names.py` | One world from a seed. Training and test worlds draw names from disjoint pools |
| `schemes.py` | The schemes as plans the year runs: cover bids, split purchases, bid rotation (in the worlds, not in the task files) |
| `author.py` | Casts the cases, runs the year, writes the answer keys and the tasks |
| `gates.py` | Checks every built world; a world that fails is drawn again |
| `harness.py` | The investigator's prompt and tools, and a loop for models behind an API |
| `grader.py` | The cost matrix and the judge (Qwen3.8-27B, thinking off) |
| `halo_env.py` | The Halo environment: one episode is one task, the reward is the grade |
| `halo_data.py` | Task files for Halo |
| `halo_run.py` | Runs Halo's own eval and training scripts with this environment registered |
| `score.py`, `metrics.py` | One command that scores a model: Halo's eval with this environment, then F1, precision, recall and the score |
| `warmstart.py` | The teacher data: Qwen3.8-27B investigates training tasks, graded-correct runs become SFT conversations |
| `eval_api.py` | A model behind an API (the teacher) on the same tasks, tools and grader |
| `halo_configs/qwen3.5-9b-warmstart-sft.yaml`, `qwen3.5-9b-tender-lora.yaml` | The Halo training configs: the supervised warm start (LoRA r64, LR 1e-4) and environmental GRPO (LoRA r64, 6 tasks × 8 tries a step). `RUN_NAME` and the paths are filled in by our launcher |
| `halo_configs/runs/s2e5_sft.yaml`, `r9_rl.yaml` | The exact configs of the final model: the warm start (5 epochs on `sft_s2.jsonl`), then RL from its merged weights (the submitted weights are its step-22 checkpoint) |
| `output/halo_eval.jsonl`, `output/halo_val.jsonl` | The test set (64 tasks, test worlds) and the validation set (64 tasks, training worlds 37-48) |
| `eval.sh` | One command that scores a model as the results were measured: rebuilds the worlds, serves the judge and the model with vLLM, scores it |
| `demo/` | The replay demo ([HuggingFace Space](https://huggingface.co/spaces/narangankit86/verran-tender-gym-demo)): four recorded test cases, `build_data.py` then `build_space.py` |
| `competition/` | Drafts of the competition's `submission.yaml` and `SUBMISSION.md` |
| `tests.py`, `test_halo_env.py` | Checks on keys, the cost matrix, credit rules and the environment |

## Use

From the folder that holds `tender_gym/`:

```bash
python -m tender_gym.author        # 48 training worlds (seeds 1-48) and 12 test worlds (1001-1012), gated, ~15 s
python -m tender_gym.halo_data     # task files in tender_gym/output/halo_data, and the eval set
python -m tender_gym.tests         # keys, cost matrix, credit rules
```

A world rebuilt from its seed is byte-identical to ours: books, truth, keys, brief and tasks.

To score a model served by vLLM (or any chat-completions server), with `HALO_ROOT` at a Halo checkout:

```bash
python -m tender_gym.score --model Qwen/Qwen3.5-9B --base_url http://localhost:8000/v1 --eval_set test --seed 1
```

`python -m tender_gym.halo_run train <config> [flags]` runs Halo's environmental GRPO with `--env_type tender_gym`.

## For the competition (post-training track)

| `submission.yaml` asks for | Here |
|---|---|
| `dataset_code` | `author.py` (worlds and tasks), `halo_data.py` (task files), `warmstart.py` (the teacher's SFT conversations) |
| `generated_with` | Nebius Token Factory: Qwen/Qwen3.8-27B (Apache-2.0) |
| `eval_command`, `eval_data` | `bash tender_gym/eval.sh <model>` (serves the model and the judge, runs `tender_gym.score`), on `output/halo_eval.jsonl` |
| `recipe` | `halo_configs/runs/s2e5_sft.yaml` (the warm start), then `halo_configs/runs/r9_rl.yaml` (RL, stopped at step 22: the submitted weights) |
| `dataset`, `checkpoint` | The training data and the step-22 weights go on HuggingFace: not in this repository |

`eval.sh` needs no key: it serves the judge itself (see "The judge"). Elsewhere the judge and the teacher run on Nebius
Token Factory, with `NEBIUS_API_KEY` in `tender_gym/.env` (git-ignored).

## The grade, and how it lines up with F2

Grader `evidence-3.3`: a full find earns up to +1, a missed fraud −2, a quiet answer on a task with no fraud +0.15, and
each finding that is not the planted fraud −0.45 (normal market activity or a lone coincidence), −0.75 (wrong facts) or
−0.15 (unexplained). So a miss costs about five false alarms: 3 points below a find, against 0.6 below a quiet answer.
The false-alarm values were a third of these until 10 Dec. At a tenth of a miss, RL from the taught model did not
reduce false alarms (GRPO scales advantages by one spread for the whole batch, so the grade's sizes carry into training);
at a fifth it did, and the final model trained that way. `environment_kwargs.false_alarm_scale` (default 1) multiplies the
false-alarm values in the training reward only, for experiments.

F2, the metric that matters most here, has no fixed price for a miss: it moves with where a model stands. At the final
model F2 values one miss at about 7 false alarms and F1 at about 3; the grade's 5 sits between. A per-task score cannot
match a whole-set metric exactly, so models are chosen on F2 and F1 directly and the grade only trains. Across 19
evaluations (every run, test and validation), the grade orders models with 0.89 rank agreement with F2 and 0.95 with F1.

## Results (11 Dec 2026)

64 tasks × 4 tries at temperature 1.0, three runs a side, graded as `eval.sh` grades. Model:
[narangankit86/verran-tender-gym-qwen3.5-9b](https://huggingface.co/narangankit86/verran-tender-gym-qwen3.5-9b); data:
[narangankit86/verran-tender-gym-data](https://huggingface.co/datasets/narangankit86/verran-tender-gym-data). F2 counts a
missed fraud as twice as costly as a false alarm; F1 weighs them alike. Precision is taken at the natural mix (21.7% of
tasks with fraud).

| Test worlds, mean of 3 runs | F2 | F2 at 5% fraud | F2 at 1% fraud | Mean grade | False alarms | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B, untrained | 0.17 | 0.07 | 0.02 | −0.53 | 56% | 0.09 | 0.21 | 0.13 |
| **9B taught, then RL (step 22)** | **0.61** | **0.36** | **0.11** | **−0.04** | **26%** | **0.43** | **0.69** | **0.52** |

F2 per run: 0.15, 0.14, 0.21 for the untrained model; 0.60, 0.67, 0.56 for ours. A fresh run of `eval.sh` on ours:
F2 0.60, false alarms 25%, recall 0.67, in 28 minutes on one H200. The design document has the teacher, the validation worlds and the runs that led here.

Why about 20% fraud: real procurement fraud is rarer, perhaps 1-5% of what an auditor reviews, but a test set drawn at
that rate would hold one to six fraud tasks and recall would rest on a handful of tries. The test set holds every fraud
task its worlds have, and the metrics are computed at the worlds' own mix (21.7%). Each task is solved on its own, so the
same recall and false-alarm rates give F2 at any fraud rate exactly: that is how the 5% and 1% columns are computed. The
mean grade is the training score averaged over the test (saying nothing every time: −0.32; the answer key: +0.33).

## The judge

The grade's judge is Qwen3.8-27B (Apache-2.0) with thinking off, two draws a finding. `eval.sh` serves its FP8 weights
with vLLM beside the model being scored, so it needs no API key; elsewhere (training, `eval_api.py`) it runs on Nebius
Token Factory. The judge decides only whether a finding's queries show the planted case's signals, and how bad a false
alarm is; whether a finding is a false alarm at all is code. The RL rewards that trained the submitted weights came from
an earlier hosted judge; re-graded by this one, the same tries keep their credit calls on 170 of 184 fraud tries, with
the same F2 for ours (0.60 against 0.59) and a little more for the untrained model (0.15 against 0.12). With thinking on,
Qwen3.8-27B agrees on 178 of 184 but thinks about 2,000 tokens a verdict, which doubles the eval's time.

## Fresh test items

Judges test on items nobody has seen. Any new seeds give new test worlds, with names from the test-only pools:

```bash
python -m tender_gym.author --test-seeds $(seq 3001 3024)
python -m tender_gym.halo_data eval-set 3001 3024 128 fresh.jsonl
bash tender_gym/eval.sh <model> "" fresh.jsonl
```

## Submitting

1. Copy `tender_gym/` to the root of the team's Halo fork, and `competition/submission.yaml` and `competition/SUBMISSION.md`
   over the fork's own `competition/` files.
2. Run Halo's `competition/setup.sh` to fill `base_commit`.
3. Fill what is left: the team lead and branch in `SUBMISSION.md`; `writeup` (HuggingFace Space or Lovable) and
   `finetune.post` (X); `repeats` (run `eval.sh` twice more for the base model and ours); `final_review: true` last.
4. Make the HuggingFace model and dataset public, then push the branch to the public fork before 13 Dec, 11:59 PM PT.

