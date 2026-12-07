# Post-training
**Goal:** post-train a model with Halo so it gets **measurably better at something useful**. The task, data, and evals are up to you. We recommend post-training only small models under 30B parameters, otherwise you will run out of credits quickly.

| Track | Partner | Model |
| `ft-gpt-oss` | ‣ OpenAI | gpt-oss |
| `ft-gemma` | ‣ Google DeepMind | Gemma |
| `ft-meta` | ‣ Meta | Muse Spark Open / Glimmer |
| `ft-mistral` | ‣ Mistral | Mistral |
| `ft-inkling` | ‣ Thinking Machines | Inkling 2 Mini / 2 Small |
| `ft-nemotron` | ‣ NVIDIA | Nemotron 3.5 Lightning |
| `ft-hf` | ‣ HuggingFace | Any small model from HuggingFace that is not covered by partner tracks (as an example, Qwen) |

The first five are the same models as the [[Optimization]]. You can use any method Halo supports: SFT, DPO, SMPO, KTO, GRPO, Offline GRPO, SDPG, reward modeling, or embedding training.

## Go big

You can go crazy with this one.

- **Synthetic data:** [[Nebius Token Factory]] and [[OpenRouter]] give you credits to generate synthetic data. Those credits also cover **building your own evals**. Do something useful!
- **White Circle as the reward:** at [[WhiteCircle]] we build a control layer for AI, and the same layer can teach a model how to behave through offline and online RL. You get credits to train models with our API as the reward. The most impressive use of it gets a special prize. See [[White Circle]].
- **Build for local use:** we recommend building something useful for local use, but you’re not limited to that.
### Other ideas

Try fine-tuning one of these large open-weight models on a useful task:

- **[Muse Spark Open](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B)** (Meta): 816B total / 42B active parameters. Support and tests are on you.
- **[Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small)** (Thinking Machines): 594B total / 17B active parameters. Halo supports [LoRA over its frozen quantized experts](https://github.com/whitecircle/halo/blob/competition/agent-docs/models/inkling2.md), with expert parallelism across at least two GPUs. Can you make it looped with like Mini ? (just a crazy idea)
We recommend trying them if you’re up for a challenge: both are complicated, compute-intensive, and can burn through credits (very) quickly.

### Why we judge the result and dont have an online leaderboard

In similar competitions built around a single fixed private eval, we’ve seen a lot of cheating and hacking, and modern coding agents make a fixed benchmark easy to game. So **we judge the result itself.**

A good example: **train a model to use fewer or lighter tool calls.** Performance on the eval you chose stays the same, while the model uses fewer tokens and less compute, and anyone can check that.

## What a submission includes

You submit your final code with `competition/submission.yaml` and `competition/SUBMISSION.md` in your public fork before the cutoff. See [[How to submit]]. 

A fine-tune submission includes:

- **The checkpoint or adapter**. **Make it public for your final submission.**
- **The training recipe:** Halo config, seed, and the command you ran + any modifications you have made.
- **The full training dataset and the code that generated it**, including which models generated it or harnesses.
- **Trajectories of your agent** if you were using one. 
- **Your eval:** code, data, and **one command that scores a model**, plus your numbers for the base model and for yours.
- **The writeup**, public on your HuggingFace Space or on Lovable, plus a **post on X** linking to it. See What goes in your writeup in [[How to submit]].
### Everything must be open source

By your final submission, everything is public:

| What | Where |
| **Training code, configs, data generation code, trajectories, eval code** | Your private repo while you work, then your public fork **at your final submission** |
| **Datasets** (training data, synthetic data, eval sets) | [HuggingFace Hub](https://huggingface.co/datasets), private while you work, **public at your final submission** |
| **Model** (checkpoint or LoRA adapter) | [HuggingFace Hub](https://huggingface.co/models), private while you work, **public at your final submission** |
| **Writeup** | HuggingFace Space or Lovable, no sign-in required |
| **Post** | X, linking to your writeup |

### Pushing datasets and models to HuggingFace

```
pip install -U huggingface_hub
hf auth login                        # paste a token with write access

# Upload a dataset
hf upload YOUR_HF_USERNAME/my-dataset ./data --repo-type dataset

# Upload a model (keep it private while you work)
hf repos create my-model --private
hf upload YOUR_HF_USERNAME/my-model ./checkpoints/final
```

Write a proper model card and dataset card: what the data or model is, how it was made, the license, and a link to your writeup. **Before your final submission, switch the model and datasets to public** in each repo’s **Settings** on HuggingFace. Don’t commit to them after the cutoff; we check.

## What we do with your submission

In this order:

1. **Rerun your eval.** We run your command on the base model and on your checkpoint, with the same sampling settings and 3 seeds. The numbers have to match what you reported, within noise.
1. **Fresh items.** We make new eval items of the same kind that nobody has seen, from your eval’s generator if it has one, and otherwise we write them ourselves. We rerun the base model and yours on them. The gain has to hold there too. This catches a model fit to its own eval.
1. **Contamination check.** We look for exact and near-duplicate overlap between your training data and both your eval and the fresh items.
1. **General check.** We run a short fixed set on the base model and yours: instruction following, general knowledge, math, and tool use. A clear drop in any of them costs points. A large drop disqualifies.
1. **Data review.** We read a random sample of 100 training rows and check that the data is what the writeup says it is, and where it came from.
1. **Efficiency claims.** If you claim fewer tokens, fewer tool calls, or lower latency, we measure them on the same serving setup for the base model and yours.
1. **Retrain.** For the **top 5 in each track**, we retrain from your recipe and seed on our compute, then rerun steps 1 and 2. The result has to reproduce.
### How we run your eval

- We clone your private diff to our secure code storage, then run it on our nodes with the GPU type you asked for, in a sandbox with general internet access. Downloads only: no uploads, except to partner services.
- **Everything must work on the public Halo image.** A patched image is OK if the patch can be applied without a restart or rebuild, and you leave clear instructions.
- **The limit for everything except retraining and evaluating the model is 30 minutes**, then it’s a hard cut. Don’t make complicated or compile-heavy optimizations. We don’t need them.

## How we score

[[WhiteCircle]] and the track partner score each submission:

| Criterion | Points |
| **Objective result** on your eval and on the fresh items, as we measured it | 35 |
| **Usefulness** | 20 |
| **Data and evals** make sense and drive the result | 20 |
| **Writeup** | 25 |

In short, we ask:

- **Usefulness:** does the model get measurably better at something people care about?
- **Reproducibility:** we rerun your evals and check that the results hold.
- **Data:** is your dataset meaningful, and does it drive the improvement?
- **Writeup:** clear results, the benchmarks you chose and why, and any real applications you’ve already tried the model in. A clean writeup with no ai slop about why your post-training makes the model useful is a large part of a strong submission. Please actually spend time on it and do not send us random vibe coded articles.
Rankings are based on the overall quality of the submission.

## Showcasing your work

Your writeup has to be on your HuggingFace Space or on Lovable. A demo people can try makes it much stronger:

- **Lovable:** host your writeup. See the [[Lovable]].
- **HuggingFace Space:** a Gradio app running your model. See the [[HuggingFace]].
- **X: share your space and model with the community!**
Remember the Platforms used section and your team lead in the writeup.

**Deadline:** Dec 10, 11:59 PM CET. 

See [[How to submit]].

