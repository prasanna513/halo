# Mistral
| **Amount** | **$100** per participant + 2 months Mistral Pro |
| **What you get** | API credits for the Mistral API and Mistral Vibe |
| **Good for** | Data generation and labelling with Mistral models, and Vibe Code as your coding agent |
| **Related tracks** | Best Mistral optimization, Best Mistral post-training |
| **Support** | `#support-mistral` on Discord |

> **Do the steps in this order.** After 2 months, Mistral Pro accounts return to the free plan unless you choose to keep the Pro account.
## 1. Create an account

Sign up at [console.mistral.ai](https://console.mistral.ai/). You’ll be asked to name your organization, and a default workspace is created for you.

## 2. Add billing information

In [Admin → Billing](https://admin.mistral.ai/organization/billing), select **Add billing information**. It takes 2–3 minutes to take effect.

## 3. Redeem your code

Follow the claim flow (see [[Credits]]) to get your Mistral gift code.

## 4. Set up Mistral Vibe 

You can use [Vibe Web](https://chat.mistral.ai/), [CLI](https://docs.mistral.ai/getting-started/quickstarts/vibe-code/install-cli), or [Desktop](https://docs.mistral.ai/vibe/code/desktop). Learn how to choose between these different options: [https://docs.mistral.ai/vibe/code/choose-cli-vscode-web-sessions](https://docs.mistral.ai/vibe/code/choose-cli-vscode-web-sessions).

Vibe Code is Mistral’s coding agent. It reads your files, edits code, runs commands, and opens PRs under your supervision, which is handy for working in the Halo codebase.

```
curl -LsSf https://mistral.ai/vibe/install.sh | bash
# or: uv tool install --python 3.14 mistral-vibe
vibe
```

## Gotchas

- **A zero balance means HTTP **`**402**` for both the API and Vibe Code.
- **Credits don’t raise your rate limits.** Rate-limit tiers depend on how much you’ve been billed in total.
- Monthly spending limits still apply while you have credits.
### Troubleshooting: API keys

If your API key doesn’t generate properly on login to Vibe or you already had Vibe installed before redeeming your Pro subscription, you can generate a new API key here: [https://chat.mistral.ai/code/extensions](https://chat.mistral.ai/code/extensions) > Advanced > Generate API key

## Docs

- [Creating an API key](https://docs.mistral.ai/getting-started/quickstarts/studio/activate-and-generate-api-key)
- [Vibe CLI](https://docs.mistral.ai/vibe/code/cli)
- [Choose CLI, VS Code, web, or Desktop sessions](https://docs.mistral.ai/vibe/code/choose-cli-vscode-web-sessions)
- [Billing and credits](https://docs.mistral.ai/admin/billing-usage/billing)
- [Subscriptions and pay-as-you-go](https://docs.mistral.ai/admin/billing-usage/subscriptions)
## Mistral’s Hugging Face

- [https://huggingface.co/mistralai](https://huggingface.co/mistralai)
