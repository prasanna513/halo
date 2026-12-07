# Optimization
**Goal:** make Halo train the model **faster or with less memory**. Anything in Halo can be changed.

You have full freedom in what you optimize. There are no kernel microbenchmarks and no `torch.profiler` numbers to game. Every track is tied to a model, and you pick what to work on inside it.

| Track | Partner | Model |
| `opt-gpt-oss` | ‣ OpenAI | gpt-oss-20b |
| `opt-gemma` | ‣ Google DeepMind | Gemma 4 26B-A4B |
| `opt-meta` | ‣ Meta | Muse Spark Open / Glimmer |
| `opt-mistral` | ‣ Mistral | Mistral Small 4 |
| `opt-inkling` | ‣ Thinking Machines | Inkling-2-Small/Mini |
| `opt-nemotron` | ‣ NVIDIA | Nemotron 3.5 Lightning |
| `opt-hf` | ‣ HuggingFace | Any small model from HuggingFace that is not covered by partner tracks (as an example, Qwen) or underlying model abstractions and anything else that touches HF ecosystem |

> **Use partner platforms too.** If you profile and benchmark your changes on Modal or Baseten, or build your writeup on [[Lovable]], disclose it in your writeup’s Platforms used section. See [[Best-use]].

## Categories

There’s no single leaderboard for open-ended optimization, so **every optimization submission is tagged with one category**:

- **Data processing**
- **Tokenization**
- **E2E SFT train step time**
- **Async RL** (overlaps and methods)
- **Weights loading / syncing**
- **Other.** We’ll add categories if needed.
‣ Mistral and ‣ Nemotron don’t have online RL in Halo yet. For them, the RL category is **offline RL** (offline GRPO), and weight syncing is **weight loading only**. Getting online RL working for them is welcome, under **Other**.

## Setting up and submitting

You work in the **private repo, cloned** from Halo (setup script does that), and submit by committing your final code with `competition/submission.yaml` and `competition/SUBMISSION.md` to your public fork before the cutoff. Everything is in [[How to submit]] (setup, the manifest, and the final steps).

**Post about it on X** if you like: share your optimization with a link to your writeup, and put the post’s address in `optimization.post`. It’s optional.

## How we measure

### GPUs and limits

Submissions are **grouped by GPU type**. Only **H100, H200, B200, B300, and RTX 6000 PRO** count. You’re ranked against submissions on the same GPU type, and we may rerun any submission on other GPU types to rank fairly.

Limits for a submission:

- **At most 30 minutes** from the start of the job to measuring the optimization’s e2e effect
- **A single node.**
- We recommend **FineWeb** to test on. You can use something else, but explain why you picked it.
### You measure first

You measure first and **report your numbers in the submission manifest**:

- **The base commit and your commit in the same job,** with the same seed, the same data, and **at least 3 repeats** each.
- **SFT step time:** sequence lengths of **1k, 2k, 4k, 8k, 16k, and 32k**, each at batch size 1 and at the largest batch that fits. Long-context work also needs **64k and 128k**.
- **Report every point, slowdowns included.** A submission with missing points isn’t judged.
### Then we rerun it

We run your reproduce command **from a clean checkout**, the same way, and compare with what you reported. We also will write additional tests.

### Reference workloads

Every track ships a **reference config per category** in the participant package, so everyone measures the same workload.

| Category | Reference workload | We measure | Must stay the same |
| Data processing | FineWeb sample, packed with the track model’s tokenizer and chat template | Time from launch to the first train step, rows per second | Training rows, hash of every batch |
| Tokenization | Same sample | Tokens per second | Token IDs, bit for bit |
| SFT step time | The track’s SFT config, with the 1k–32k sweep above | Tokens per second per GPU at every sweep point, peak memory | Loss over the first 200 steps within tolerance of base, same seed |
| Async RL | Async GRPO config on the reference coding environment, fixed number of steps | Trained samples per second | Reward curve no worse than base; trainer–engine log-prob gap no worse than base |
| Offline RL (Mistral, Nemotron) | Offline GRPO config on a fixed set of pre-generated rollouts | Trained samples per second | Loss and policy updates within tolerance of base, same seed |
| Weights loading / syncing | The track’s async GRPO config | Seconds to load, seconds per sync | Served log-probs bit-identical after pushing unchanged weights |
| Other | What you declare in the manifest | What you declare | What you declare; we may add checks |

What that means for each track:

| Track | SFT step time | Async RL | Weights loading / syncing |
| `opt-gpt-oss` | Full fine-tune with expert parallel: [`gpt-oss-20b-sft-ep8`](https://github.com/whitecircle/halo/blob/competition/scripts/benchmarks/reference/configs/gpt-oss-20b-sft-ep8.yaml) and [layouts from ep1 to ep8](https://github.com/whitecircle/halo/tree/competition/scripts/benchmarks/reference/configs) | Full fine-tune: [`gpt-oss-20b-online-grpo-ep2`](https://github.com/whitecircle/halo/blob/competition/scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml) | Full weight push: [`gpt-oss-20b-weight-sync-ep2`](https://github.com/whitecircle/halo/blob/competition/scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml) |
| `opt-gemma` | Full fine-tune with expert parallel: [`gemma4-26b-a4b-sft-ep8`](https://github.com/whitecircle/halo/blob/competition/scripts/benchmarks/reference/configs/gemma4-26b-a4b-sft-ep8.yaml), [`gemma4-26b-a4b-sft-ep2`](https://github.com/whitecircle/halo/blob/competition/scripts/benchmarks/reference/configs/gemma4-26b-a4b-sft-ep2.yaml) | Full fine-tune | Full weight push |
| `opt-mistral` | Full fine-tune with expert parallel: [`mistral-small-4-sft-ep8`](https://github.com/whitecircle/halo/blob/competition/scripts/benchmarks/reference/configs/mistral-small-4-sft-ep8.yaml) | Offline GRPO: [`mistral-small-4-offline-grpo-ep8`](https://github.com/whitecircle/halo/blob/competition/scripts/benchmarks/reference/configs/mistral-small-4-offline-grpo-ep8.yaml) | Loading only |
| `opt-meta` | LoRA  | Offline GRPO | Loading for Muse Spark. Sync for Glimmer |
| `opt-inkling` | LoRA over frozen quantized experts in case of Small. Full-FT Mini: [`inkling2-small-sft-lora-ep4`](https://github.com/whitecircle/halo/blob/competition/scripts/benchmarks/reference/configs/inkling2-small-sft-lora-ep4.yaml), [`inkling2-mini-sft-lora-1gpu`](https://github.com/whitecircle/halo/blob/competition/scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml) | LoRA, vLLM, 2 GPUs serve and 2 train | LoRA adapter sync. Should not be model specific |
| `opt-nemotron` | Full fine-tune, Mamba layers included: [`nemotron-3.5-lightning-sft-ep8`](https://github.com/whitecircle/halo/blob/competition/scripts/benchmarks/reference/configs/nemotron-3.5-lightning-sft-ep8.yaml), [`nemotron-3.5-lightning-sft-lora-ep8`](https://github.com/whitecircle/halo/blob/competition/scripts/benchmarks/reference/configs/nemotron-3.5-lightning-sft-lora-ep8.yaml) | Offline GRPO: [`nemotron-3.5-lightning-offline-grpo-ep8`](https://github.com/whitecircle/halo/blob/competition/scripts/benchmarks/reference/configs/nemotron-3.5-lightning-offline-grpo-ep8.yaml) | Loading only |
| `opt-hf` | The HuggingFace model you choose, with the config you name in the manifest: [`qwen3-4b-sft-1gpu`](https://github.com/whitecircle/halo/blob/competition/scripts/benchmarks/reference/configs/qwen3-4b-sft-1gpu.yaml), [`qwen3-8b-sft-fsdp2`](https://github.com/whitecircle/halo/blob/competition/scripts/benchmarks/reference/configs/qwen3-8b-sft-fsdp2.yaml), [`qwen3.5-35b-a3b-sft-ep8`](https://github.com/whitecircle/halo/blob/competition/scripts/benchmarks/reference/configs/qwen3.5-35b-a3b-sft-ep8.yaml) | Async GRPO if Halo serves the model on vLLM or SGLang, otherwise offline GRPO: [`qwen3-4b-offline-grpo-1gpu`](https://github.com/whitecircle/halo/blob/competition/scripts/benchmarks/reference/configs/qwen3-4b-offline-grpo-1gpu.yaml) | Weight push if it has async GRPO, otherwise loading only |

Data processing and tokenization use each track model’s own tokenizer, so they’re open in every track.

## How we score

Each submission can earn **up to 100 points**:

| Criterion | Points |
| End-to-end train time decrease | 35 |
| Uniqueness: first to suggest, implement, and measure it | 20 |
| Single step time (if applicable) | 15 |
| Lines of code and modularity | 15 |
| Writeup | 15 |

### Gain

- Your gain is the **geometric mean of the speedup at every point you measured.**
- **A slowdown at any point lowers it.**
- A change within measurement noise counts as 0.
### Ranking

- In each category, the submission with the **largest gain gets full points** for gain. Every other submission in that category gets points in proportion to its gain. For example, half the best gain earns half the points.
- Each track is ranked by total score, **separately for each GPU type**.
- The judges pick the winners from the top of each ranking.
Uniqueness is decided by **our logs of your private repo**: every 30 minutes we log your pushed branches and when we first saw it, and that decides who was first with a method.

**Reused work counts less.** If your gain mostly comes from plugging in something that already exists, like an existing kernel or library (for example FlashAttention 4), it earns less credit than original work. Say what you reused in your writeup.

## Tools for measuring

Halo comes with benchmarking tools you can use while you iterate. Run them in `whitehalo shell` from your private repo:

```
# Ad-hoc benchmark on one 8-GPU node
torchrun --nproc_per_node=8 tests/gpu/profiling/benchmark_sft_ep.py \
    --model gpt-oss-20b --ep 2 --seq 4096 --steps 10 --warmup 3
# Also available: benchmark_sft_dense.py, benchmark_smpo_ep.py

# Check that your change didn't alter results compared with a base commit
make verify-ep BASE=<sha>      # also verify-cp, verify-artifacts, verify-efficiency
```

You can also turn on `enable_efficiency_metrics: true` in a config to log efficiency metrics during a normal run. See [throughput benchmarks](https://whitecircle.com/halo/docs/agent-docs/optimization/throughput-benchmarks). For your reported numbers, use a reference row from `[scripts/benchmarks/reference/](https://github.com/whitecircle/halo/tree/competition/scripts/benchmarks/reference)` on the `competition` branch.

**Reference benchmarks:** `python scripts/benchmarks/reference/compare.py run <row> --base <base_commit>` measures your base commit and your checkout side by side. Don’t edit the kit’s files, `rows.yaml`, a row’s config or its data, and never write the result block by hand. See [Reference benchmarks in AGENTS.md](https://github.com/whitecircle/halo/blob/competition/AGENTS.md#reference-benchmarks).

**Profiling:** `enable_torch_profiler: true` for per-rank traces, `halo run trace-report` for TraceLens workbooks, `halo run py-spy-diag`, and `halo run nvlink-health` to check NVLink before a run. See the [debugging guide](https://github.com/whitecircle/halo/blob/competition/agent-docs/reference/debugging.md).

**Where to look for each category** (docs and code): see [Working in Halo in AGENTS.md](https://github.com/whitecircle/halo/blob/competition/AGENTS.md#working-in-halo).

## Tips

- **Report every point.** One missing sweep point means the submission isn’t judged.
- **Watch for slowdowns.** A big win at 32k that costs you at 1k lowers your geometric mean.
- **Commit and push to your private repo as you go.** Uniqueness goes to whoever was first with a method, by our logs.
- **Keep changes small and modular.** Lines of code and modularity are worth 15 points. If it works for more models, it is a better piece of code.
- **Don’t break correctness.** Every category has a “must stay the same” check.
- **Sharing code privately with other teams isn’t allowed.** Discussing ideas publicly, such as on Discord, is fine.
