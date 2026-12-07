# HuggingFace
| **Amount** | **150 compute credits** per participant |
| **What you get** | Compute credits to run your Halo project, plus a place to host your datasets, models, and demo |
| **Good for** | GPU Spaces for your showcase, HuggingFace Jobs, Inference Endpoints, and hosting everything you submit |
| **Related tracks** | Best HuggingFace optimization, Best HuggingFace post-training, and every [[Post-training]] submission (datasets and models must go on the Hub) |
| **Support** | `#support-huggingface` on Discord |

## 1. Create an account

Sign up at [huggingface.co/join](https://huggingface.co/join) and verify your email.

## 2. Claim your credits

1. **Coupon link from an email** (`huggingface.co/coupons/claim/...`): open it while signed in to HuggingFace.
1. **Organization invite:** accept the invite. Then bill compute to the organization, for example with `hf jobs run --namespace ORG_NAME ...`. Otherwise it’s charged to your personal account.
1. If you did not have an account before the previous step, PLEASE fill in this form [[page]] 
Check that it worked: look at the **Credits** card in [Settings → Billing](https://huggingface.co/settings/billing), or in the organization’s settings if your credits are on an organization. Hover over it to see the expiry date.

Credits cover Jobs, Inference Endpoints, Inference Providers, GPU Spaces, extra ZeroGPU quota, and private storage.

## 3. Create a token

Go to [Settings → Access Tokens](https://huggingface.co/settings/tokens), click **New token**, and choose **Write**, because you’ll be pushing datasets and models. Add it to your Halo `.env`:

```
HF_TOKEN=hf_...
```

## 4. Push your datasets and models

```
pip install -U huggingface_hub     # or: brew install hf
hf auth login

hf upload YOUR_USERNAME/my-dataset ./data --repo-type dataset
hf upload YOUR_USERNAME/my-model ./checkpoints/final
```

`huggingface-cli` has been removed. Use `hf`.

## 5. Build your demo Space

Create one at [huggingface.co/new-space](https://huggingface.co/new-space), or from the CLI:

```
hf repos create my-demo --repo-type space --sdk gradio
```

Then pick GPU hardware for it in the Space’s **Settings**. That’s where your credits are used.

## 6. Run compute with Jobs

Jobs need a positive credit balance. The default timeout is 30 minutes, so set `--timeout` for longer runs.

Here is a cookbook on how to run Halo on Jobs:

## What 150 credits buy you

Compute is billed per minute, so how far your hours go depends on the hardware:

| Hardware | Price/hr | Good for |
| RTX 6000 PRO | $2.75 | Blackwell optimizations |
| H200 | $5.00 | Heavy training |

## Gotchas

- **GPU Spaces run until you stop them.** Set a **sleep time** or pause the Space when no one’s using it, or it’ll quietly use up your credits.
- **Gradio and Docker Spaces may need a paid plan to create** (PRO for personal accounts), and brand-new accounts can’t host free ZeroGPU Spaces. If you’re blocked, ask in `#support-huggingface`, or use [[Lovable]] for your demo.
- Paying for compute needs a credit card with 3-D Secure.
- Credits have an **expiry date**, shown on the billing page.
## Docs

- [Billing and credits](https://huggingface.co/docs/hub/billing)
- [Spaces](https://huggingface.co/docs/hub/spaces-overview) and [Spaces GPUs](https://huggingface.co/docs/hub/spaces-gpus)
- [Jobs quickstart](https://huggingface.co/docs/hub/jobs-quickstart)
- `[hf](https://huggingface.co/docs/huggingface_hub/main/en/guides/cli)`[ CLI guide](https://huggingface.co/docs/huggingface_hub/main/en/guides/cli)
