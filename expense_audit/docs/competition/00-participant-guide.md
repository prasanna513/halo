# Halo Competition: Participant Guide
Attention, this is an externally shared page

### Congratulations, you’re in!

If you’re reading this, you’ve been accepted to the **Halo Competition**, the largest post-training competition ever. Welcome!

Over ten days (**Dec 1–10**) you get to choose from 22 tracks to compete in, with **$400k in prizes** ($250k of it in cash), **$5M in compute and API credits**, and a lot of very smart people to build with. We’re really glad you’re here.

This guide covers everything you need: how the tracks work, how to submit, how to claim your credits, and where to get help.

### First steps

1. **Star the Halo repo:** [github.com/whitecircle/halo](https://github.com/whitecircle/halo). It helps us a lot!
1. **Join Discord.** You got an invite when you were accepted. See [[Discord]].
1. **Run the setup script** and install our GitHub App on both repos it creates. See [[How to submit]].
1. **Claim your credits.** 
1. **Pick your track(s).** Read about the two main tracks below.
1. **Sort out your GPUs.** See [[Compute]].
1. **Know how to submit.** See [[How to submit]].
1. **Read the rules.** See the [Halo Competition Terms](https://whitecircle.com/halo/competition/terms.md) and the [[FAQ]].

The one rule: everything runs on Halo
The whole point of this competition is to use **[Halo](https://github.com/whitecircle/halo)**, our open-source post-training framework (from SFT to multi-turn RL).

There are two principal types of tracks: 

- [[Optimization]]** :** make Halo faster and leaner.
- [[Post-training]]** :** train your model with Halo.
**A submission that doesn’t use Halo can’t win**, however impressive it is.

Key dates
| Date | What happens |
| **Dec 1** | Competition starts |
| **Dec 10, 11:59pm CET** | Submissions close. |
| **Dec 11–17** | We rerun and judge every submission |
| **Dec 18** | Winners announced |

You don’t have to be around for all ten days. Drop in and out as you like, as long as you submit something that runs before the cutoff. → [[How to submit]]

### Two main tracks, plus best-use prizes

There are only **two kinds of tracks**: **optimization** and **post-training**. The partner “best use” tracks aren’t separate projects. They reward how well you use a partner’s platform inside your optimization or post-training work. You can enter as many tracks as you want. Teams are 1–4 people (see [[Teams]]).

### 1. [[Optimization]]

**Make Halo faster and leaner** on gpt-oss, Gemma, Mistral, Inkling, Muse, Nemotron, or any other model available on HuggingFace.

- **Scored on measured speedups:** you measure and report, then we rerun from a clean checkout. Ranked per category and per GPU type.
- **Work in private, then publish.** You build in a **private repo** with Halo’s code, so nobody can see your work mid-competition. To submit, you push your final code to your **public fork** before the cutoff.
- Good-performing optimizations will be merged into Halo afterwards.
→ [[Optimization]]

### 2. [[Post-training]]

**Use Halo to post-train** gpt-oss, Gemma, Mistral, Inkling, Muse, Nemotron, or any HuggingFace model on a task of your choice.

- Judged by White Circle and the track’s partner. We rerun your eval, test on fresh items, check for contamination, and score the result, usefulness, data, and writeup.
- **Everything must be open sourced at the end of the competition:** code, agentic trajectories, datasets, and models, with datasets and models on HuggingFace.
- Show off your work with a [[HuggingFace]] Space and/or a [[Lovable]] app.
→ [[Post-training]]

### On top of either: [[Best-use]]

If you use **Modal, Baseten, Nebius Token Factory, OpenRouter, Firecrawl, Lovable, or White Circle** in your optimization or post-training project, you’re also competing for that partner’s best-use prize. You don’t need a separate project. Use the partners where they help your main project, for example:

- [[OpenRouter]]  and [[Nebius Token Factory]] to label data, 
- [[Modal]], [[Baseten]], [[HuggingFace]], [[NVIDIA]] to launch training jobs and run experiments
- [[Firecrawl]] to collect real-world data for datasets and evals, with web search and Firecrawl Alexandria in your RL runs
- [[WhiteCircle]] to reward agentic trajectories in your RL runs and prevent reward hacking
- [[Lovable]] to showcase your results
You get free credits for all of these. One project can compete for its main track and several best-use prizes at the same time. AWS also picks a best overall project from across all tracks.

→ [[Best-use]]

### Prizes

- **Best projects overall:** $30k / $15k / $10k in cash
- **Every track:** $5k / $3k / $1k in cash, plus a special prize from the partner
→ [[Prizes]]

### Getting started with Halo

Halo needs **NVIDIA Hopper (H100, H200) or Blackwell (B200, B300, RTX 6000 PRO) GPUs** on an x86_64 Linux machine. It doesn’t run on a Mac, a laptop, or a gaming PC. That’s expected, and you don’t need local GPUs for this competition. Launch your training runs on one of [[Compute]] providers.

You start it with `**whitehalo**`, our launcher on PyPI: it pulls the right image for your GPUs and runs Halo in it, so nothing gets compiled on your machine.

> **Install **`**whitehalo**`**, not **`**halo**`**.** `pip install halo` is an unrelated package on PyPI (terminal spinners). Halo’s compiled kernels exist only in the image, and `whitehalo` runs them there.
**Use the 1.3.0 stable release of both **`**whitehalo**`** and Halo, and nothing else.** `whitehalo` 1.3.0 comes with the new Halo 1.3.0 images. If you change Halo itself, build on Halo’s `competition` branch: the setup script starts your private repo from it. Pre-releases (`rc` versions) and older versions aren’t supported in the competition.

On a machine with Hopper or Blackwell GPUs (your own server, or inside a Modal or HuggingFace Jobs container):

```
# 1. Install the launcher (Python 3.12+, nothing compiled on your machine)
pip install whitehalo==1.3.0

# 2. Check Docker, NVIDIA driver, GPU type and disk
whitehalo doctor

# 3. Pull the Halo image for your GPUs (Hopper or Blackwell, picked automatically)
# add --with-vllm for online or environmental GRPO
whitehalo setup

# 4. In your private repo: add your keys (HF_TOKEN, WHITECIRCLE_API_KEY, ...)
cp .env.example .env

# 5. First run, from inside your private repo (it is mounted into the container)
whitehalo launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml -n 1 -- --report_to=none
```

Run `whitehalo launch --help` to see all options, add `--dry-run` to any launch to see the exact container command, and use `whitehalo shell` for a shell inside the container. 

**No GPUs?** Use your [[Modal]], [[NVIDIA]], and [[HuggingFace]] credits. See [[Compute]]. 
**Want a coding agent?** Your [[OpenAI]] credits cover **Codex**, and your [[Mistral]] credits cover **Mistral Vibe**.

- Installation: [whitecircle.com/halo/docs/installation](https://whitecircle.com/halo/docs/installation)
- whitehalo launcher and SDK: [whitecircle.com/halo/docs/whitehalo](https://whitecircle.com/halo/docs/whitehalo)
- Docs: [whitecircle.com/halo/docs](https://whitecircle.com/halo/docs)
[[Credits]] (sub-page)
[[Tracks]] (sub-page)
[[Compute]] (sub-page)
[[Prizes]] (sub-page)
[[How to submit]] (sub-page)
[[Teams]] (sub-page)
[[Discord]] (sub-page)
[[FAQ]] (sub-page)
