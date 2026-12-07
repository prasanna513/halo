# Compute
### Where to get GPUs

You don’t need your own GPUs. Our partners give every accepted participant compute credits. This page explains where to get GPUs and how to make the credits last.

### What Halo needs

Halo runs in a Docker image on **NVIDIA Hopper or Blackwell GPUs**:

| GPUs | Supported |
| H100 / H200 (Hopper) | Yes |
| B200 / B300 / RTX 6000 PRO (Blackwell) | Yes |
| Anything else (A100, RTX 3090 / 4090, Macs, laptops) | No |

> Anything else (A100, RTX 3090 / 4090, Macs, laptops)
Please do not waste time adding support for those, we do not plan to support older GPUs or other hardware (for now).

`whitehalo setup` pulls the right image for your GPUs, and `whitehalo doctor` checks that a machine can run Halo. **No Hopper or Blackwell GPU on your machine? That’s normal.** Use Modal or HuggingFace Jobs, below.

The images are **x86_64 only** and need **NVIDIA driver R580+**. Halo won’t run on a laptop or a Mac. See the [installation docs](https://whitecircle.com/halo/docs/installation.md).

> **About AWS:** ‣ AWS provides the GPUs that **we** use to rerun and evaluate submissions. They aren’t available to participants, so there are no AWS credits to claim.

### Where to get GPUs

| Source | What you can run |
| [[Modal]] | Serverless H100, H200, B200, B300 and RTX 6000 PRO, up to 8 GPUs per container |
| [[HuggingFace]] | Jobs (up to H200, plus RTX 6000 PRO) and GPU Spaces for demos |
| [[NVIDIA]] Brev | On-demand VMs from several clouds: B200, H200, H100 and RTX PRO 6000, up to 8 GPUs per instance |
| [Your own hardware](https://whitecircle.com/halo/docs/installation) | Anything Hopper or Blackwell |

### Not training GPUs, but they save GPU time

| Source | Use it for |
| [[Baseten]], [[Modal]], [[NVIDIA]]  | Sandboxes for RL rollouts (for Baseten use `--halo-rollout-backend baseten`) and Model APIs for data generation |
| [[OpenRouter]] , [[Mistral]] , [[OpenAI]] [[Meta]], [[Nebius Token Factory]]  | Data generation, labelling, cleanup |
| [[Firecrawl]]  | Web search, scraping, and Firecrawl Alexandria for datasets, evals, and RL grounding |
| [[WhiteCircle]]  | Scoring RL trajectories |

Running data generation and judging through APIs means your GPU budget goes to training, not to hosting models.

### How far credits go

- [[Modal]]**:** an H100 costs about $3.95/hr, so $200 is about **50 H100-hours**, or roughly 6 hours on an 8×H100 node. A B200 costs about $6.25/hr, so $200 is about 32 B200-hours.
- [[HuggingFace]]**:** 150 credits go furthest on the smaller of the supported GPUs.
- **Teams pool credits.** Each member gets their own, so a team of four has four times as much. See [[Teams]].
### Making credits last

- **Debug small first.** Get your pipeline working on one GPU with a small model before you scale up. The `qwen3-4b-ultrachat-lora` example is a good starting point.
- **Use LoRA** on big models where it makes sense.
- **Move inference to APIs:** data generation and judges on [[Nebius Token Factory]], [[OpenRouter]], [[Mistral]], [[Meta]], or [[OpenAI]], and code execution on [[Modal]] or [[Baseten]] sandboxes.
- **Shut down idle GPUs** and set budgets on every platform that supports them.
- **Optimization tracks:** you’re ranked against submissions on the **same GPU type**, and only **H100, H200, B200, B300, and RTX 6000 PRO** count. Measure on one of those, with the base commit and yours in the same job. See How we measure.
### Running out?

If you run out of credits, let us know in `#support`. We can’t promise anything, but we’ll try to work something out.

