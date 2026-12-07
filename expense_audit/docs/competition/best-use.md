# Best-use
**Best-use tracks aren’t separate tracks.** There are two main types of tracks, [[Optimization]] and [[Post-training]]. Best-use prizes go to the optimization or post-training projects that make the best use of a partner’s platform along the way.

So you don’t build one project “for Modal” and another “for Firecrawl”. You build **one** Halo project, use whichever partner platforms help, and that project competes for its main track **and** for the best-use prize of every partner you used.

> **Example:** a Gemma post-training project generates its training data with Nebius Token Factory and OpenRouter, trains on Modal, uses White Circle as the RL reward, and has a Lovable demo. It competes for **Best Gemma post-training** plus **Best use of Nebius Token Factory, OpenRouter, Modal, White Circle, and Lovable**.

## The best-use tracks

| Partner | Track | How it fits into your project |
| [[Modal]] | Best use of Modal | Serverless GPUs and sandboxes for your Halo runs |
| [[Baseten]] | Best use of Baseten | Sandboxes for your rollouts, and API credits for data generation |
| [[Nebius Token Factory]] | Best use of Token Factory | Generating synthetic training data with open models, and judging base vs. tuned models on the same prompts |
| [[OpenRouter]] | Best use of OpenRouter | Hundreds of models behind one API, for data generation and judging |
| [[Firecrawl]] | Best use of Firecrawl | Real-world data for datasets and evals, plus web search and Firecrawl Alexandria in RL |
| [[Lovable]] | Best use of Lovable | Showcasing your results, or building useful tools for Halo users |
| [[WhiteCircle]] | Best use of White Circle | Scoring agent trajectories as the reward in RL runs |
| ‣ AWS | Best overall project | Picked by AWS from across **all** tracks. There’s nothing extra to do. |

## Your credits cover all of this

Every accepted participant gets credits from the partners, and using them is free — go to [[Credits]]  to learn more.

## Ideas: where partners fit into a Halo project

These are starting points, not requirements! Mix and match.

### Generate synthetic data: [[OpenRouter]], [[Nebius Token Factory]]

- **SFT data:** have large open models on Token Factory, or any model on OpenRouter, write traces for your task. Then filter them with a judge model (maybe whitecircle 👀).
- **Preference pairs for DPO, KTO, or SMPO:** sample answers from several models through OpenRouter, have a strong model pick the better one, and train on the pairs.
- **RL prompt sets:** generate tasks with verifiable answers (math, code, tool use) for GRPO.
- **Evals:** use a panel of judge models to compare your trained model against the base model.
### Launch training and experiment: [[Modal]], [[Baseten]], [[HuggingFace]], [[NVIDIA]] 

- **Modal:** run Halo training jobs on serverless H100s or B200s (up to 8 GPUs per container). It’s good for hyperparameter sweeps, ablations, and comparing methods side by side without managing servers.
- **Sandboxes for RL rollouts:** agents that write and run code need somewhere safe to execute it. Launch with `--halo-rollout-backend modal` or `--halo-rollout-backend baseten` to run your RL environments’ code on hosted sandboxes.
- **Baseten:** use sandboxes for rollouts, and Model APIs to generate data at scale.
- **HuggingFace:** your **150 HuggingFace credits** cover Jobs for training and eval runs, and GPU Spaces for demos. The Hub hosts your datasets and models, which post-training requires anyway. HuggingFace has its own optimization and post-training tracks rather than a best-use track. See [[HuggingFace]].
- **For optimization projects:** profile and benchmark your Halo changes on partner GPUs, before and after, on the same hardware. Only our reruns count in the end, but you need reliable numbers to iterate on.
### **Collect real-world data and build web agents: **[[Firecrawl]]

- **Training datasets:** crawl documentation, websites, or knowledge bases and get clean Markdown or structured JSON. Use it as grounding for generating domain-specific SFT data and preference pairs.
- **Web agents with RL:** give your model access to Firecrawl as a tool during environmental GRPO rollouts. Train it to search, navigate websites, retrieve relevant information, and answer questions grounded in real-world sources.
- **Grounded rewards:** use extracted web content as evidence to verify model answers and reward factual accuracy, correct citations, and efficient tool use.
- **Structured sources with Firecrawl Alexandria:** pull Q&A pairs, papers, datasets, and filings from hundreds of data providers (Stack Exchange, arXiv, PubMed, Hugging Face Hub, SEC) through one API, and search 41M+ papers in the free Firecrawl Research Index.
### Reward agentic trajectories: [[WhiteCircle]]

- **Use White Circle as the reward in RL itself.** Train a multi-turn, tool-using agent with Halo’s environmental GRPO, and have White Circle score every turn, including tool calls (`view: full`), against policies you define.
- **Combine rewards:** for example, task accuracy plus White Circle policies like “no destructive shell commands”, “don’t leak secrets”, or “stay within the user’s instructions”. That way the agent learns to be both capable and safe.
- **Detect reward hacking:** RL agents are good at finding shortcuts, like editing the tests, hardcoding expected outputs, special-casing the grader, or claiming success without doing the work. Write White Circle policies that describe these hacks and score full trajectories (`view: full`), so tool calls like `sed -i tests/...` get flagged. Use the per-policy flag rates to see when and how hacking starts, and use the policies as a reward term so the hacks get penalized instead of rewarded.
- **Secure code:** the [Halo × White Circle cookbook](https://whitecircle.com/halo/docs/cookbooks/halo-whitecircle-cookbook) trains Qwen3-4B and Gemma 4 to write more secure code this way, and is a good template.
- We have a script which creates pretty good policies straightaway in Halo.
- **Setup steps:** [[White Circle]].
### Showcase: [[Lovable]] or [[HuggingFace]] Spaces

- **A demo app** for your trained model, where people try it next to the base model.
- **A results dashboard:** training curves, ablations, and before/after examples.
- **Tools for Halo users:** a config builder, a run comparison viewer, a dataset explorer. Anything that makes Halo easier to use counts.

## How to enter

1. **Submit your optimization or post-training project as usual** by **Dec 10, 11:59 PM CET**. See [[How to submit]].
1. **When you submit, list every partner platform you used.** That’s how you enter their best-use tracks.
1. **Disclose every platform in your writeup’s “Platforms used” section** (required). Say exactly how you used each one: what ran where, how much, and why. For example: “Trained on Modal, 8×H100, about 6 hours.” That’s what each partner’s judges read, and a platform you don’t disclose can’t count. 
The usual rules still apply:

- **Halo is required.** As an example, great [[Modal]] project that doesn’t use Halo isn’t eligible.
- **Everything is public by your final submission:** code in your public fork, and models and datasets on [[HuggingFace]].
- **Judging is subjective.** [[WhiteCircle]] and each partner pick the winners of their best-use track.
