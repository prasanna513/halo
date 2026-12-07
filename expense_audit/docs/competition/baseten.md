# Baseten
| **Amount** | **$200** per participant |
| **What you get** | Compute credits: sandboxes for your rollouts, plus API credits for data generation |
| **Good for** | Sandboxed code execution in RL environments, and calling hosted open models to generate synthetic data |
| **Related tracks** | Best use of Baseten |
| **Support** | `#support-baseten` on Discord |

## 1. Create a Baseten account

Sign up at [app.baseten.co/signup](https://app.baseten.co/signup).

## 2. Claim your credits

Baseten applies credits **directly to your workspace**, so you need to have one first. After you create a workspace, please fill in this form. Credits are applied on the Baseten side in batches.

After you sign up (follow instructions on the page), submit [[page]] 

There is going to be an alert about this in `#announcements-credits`  + you will receive an email about it.

Check that it worked: your credits appear under **[Organization settings → Billing and usage](https://app.baseten.co/settings/billing)**. If they don’t show up, ask in `#support-baseten`.

> **Add a payment method** under **Billing → Update payment method**. If your credits run out and there’s no payment method on file, Baseten deactivates your models until you add one.
## 3. Create an API key

1. Go to **[Organization settings → API keys](https://app.baseten.co/settings/api_keys)** and choose **Create API key**.
1. Give it a name, pick **Personal** or **Team**, set an expiration, and create it. The key is shown **once**.
1. Add it to your Halo `.env`:
```
BASETEN_API_KEY=...
```

## 4. Use it with Halo

- **Hosted sandboxes for RL environments:** launch with `--halo-rollout-backend baseten` to run your environments’ code execution on Baseten sandboxes. Python REPL tools still run on the training host unless you set `HALO_SANDBOX_REPL=1`. See [Halo’s sandbox docs](https://whitecircle.com/halo/docs/agent-docs/training-methods/async-grpo/environments/sandbox.md#baseten-sandboxes).
- **Data generation with Model APIs:** the API is OpenAI-compatible, at base URL `https://inference.baseten.co/v1`:
```
from openai import OpenAI
client = OpenAI(base_url="https://inference.baseten.co/v1", api_key="YOUR_BASETEN_API_KEY")
```

## Gotchas

- **Rate limits for Model APIs are low on unverified accounts:** 15 requests per minute and 100k tokens per minute, rising to 120 RPM and 500k TPM once verified. If you’re generating data at scale, email [support@baseten.co](mailto:support@baseten.co) to get verified.
- Personal API keys must expire within 90 days, and keys unused for 30 days are revoked automatically.
- “Enforce budget” only stops Model APIs, not dedicated deployments or training jobs.
## Docs

- [Quickstart](https://docs.baseten.co/quickstart)
- [Sandboxes](https://docs.baseten.co/sandboxes/overview)
- [Model APIs: pricing and limits](https://docs.baseten.co/inference/model-apis/pricing-and-limits)
- [Billing](https://docs.baseten.co/organization/billing)
