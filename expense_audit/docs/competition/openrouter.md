# OpenRouter
| **Amount** | **$15** per participant |
| **What you get** | API credits for hundreds of models behind one API |
| **Good for** | Generating data and judging outputs. Halo’s `judge` reward uses OpenRouter by default. |
| **Related tracks** | Best use of OpenRouter |
| **Support** | `#support-openrouter` on Discord |

## 1. Claim your code

Codes are single-use and can’t be transferred. Follow the claim flow (see [[Credits]]) to get your invite code for the workspace. 

## 2. Redeem it

1. Sign up at [openrouter.ai](https://openrouter.ai/).
1. Go to **[openrouter.ai/redeem](https://openrouter.ai/redeem)** and enter your code. Each code can be redeemed once per account.
1. Check your balance at [openrouter.ai/settings/credits](https://openrouter.ai/settings/credits).
## 3. Create an API key

1. Go to [openrouter.ai/keys](https://openrouter.ai/keys) and create a key. Give it a name and **set a credit limit**, so a runaway script can’t use up your whole balance.
1. Add it to your Halo `.env`:
```
OPENROUTER_API_KEY=sk-or-...
```

## 4. Use it

The API is OpenAI-compatible:

```
from openai import OpenAI

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key="sk-or-..."
)

resp = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[{"role": "user", "content": "Hello!"}],
)
```

**In Halo:** an LLM-as-a-judge reward term (`source: judge`) calls OpenRouter through `OPENROUTER_API_KEY`. See the [reward terms docs](https://whitecircle.com/halo/docs/agent-docs/training-methods/grpo/rewards.md).

## Gotchas

- **$15 goes quickly on frontier models.** Use OpenRouter for judging, evals, and small batches. For bulk data generation, use your Token Factory ($150) or Mistral ($100 plus 2 months of Pro) credits.
- **Free models (**`**:free**`**) have their own rate limits:** 20 requests per minute, and a small daily cap on accounts with little purchase history. Use paid models for anything at scale.
- Promo credits **expire** on the date set when they’re issued, and you can’t transfer them to another account.
- Check the remaining balance from code with `GET https://openrouter.ai/api/v1/key`.
## Docs

- [Quickstart](https://openrouter.ai/docs/quickstart)
- [Authentication and API keys](https://openrouter.ai/docs/api_reference/authentication)
- [Rate limits](https://openrouter.ai/docs/api/reference/limits)
- [FAQ](https://openrouter.ai/docs/faq)
