# Nebius Token Factory
| **Amount** | **$150** per participant |
| **What you get** | $100 credits for Nebius Token Factory, inference platform for open models
+$25 credits for Token Factory and $25 for Nebius AI Cloud after signing up for Builders Program   |
| **Good for** | Generating synthetic training data (SFT sets, preference pairs, RL prompts) with large open models |
| **Related tracks** | Best use of Token Factory |
| **Support** | `#support-nebius` on Discord |

## 1. Claim your promo code

1. Fill out [the form](https://nebius.com/promo-code?utm_promo_event_code=2026-12-white-circle-halo-competition&utm_promo_code_type=Token_Factory&utm_promo_activation_code=WCHAL026&utm_promo_campaign_id=FY26Q4_FM_TF_COM_ENG_NB_EMEA_White-Circle-Hackathon) to get a $100 Token Factory promo code.
1. You will receive an email with your unique promo code and further instructions.
## 2. Create an account

1. Go to [tokenfactory.nebius.com](https://tokenfactory.nebius.com/) and sign in with Google or GitHub.
1. **Set up billing.** You can use the promo code to set up the account to start. It will automatically apply to your balance. Once you’re in, check in profile —> **Account balance.**
## 3. Create an API key

1. Go to [API keys](https://tokenfactory.nebius.com/project/api-keys) and click **Create API key**.
1. Name it and click **Create**. Copy the key right away, because you can’t view it again.
## 4. Use it

The API is OpenAI-compatible:

```
from openai import OpenAI

client = OpenAI(
    base_url="https://api.tokenfactory.nebius.com/v1/",
    api_key="YOUR_NEBIUS_API_KEY",
)
resp = client.chat.completions.create(
    model="MODEL_ID",  # pick one from the model list in the console
    messages=[{"role": "user", "content": "Write a tricky math word problem."}],
)
```

If you’re generating a lot of data, watch your [rate limits](https://tokenfactory.nebius.com/project/rate-limits).

## 5. Get more credits 

Join Nebius for Builders community [here](https://dev.nebius.com/builders?utm_source=event&utm_medium=instruction&utm_campaign=FY26Q4_FM_TF_COM_ENG_NB_EMEA_White-Circle-Hackathon) to get +$25 for Token Factory, and in addition to that - $25 in AI Cloud credits, $25 for real-time search to AI apps and agents on Tavily and more perks. If you’re already a part of Builders program, please text to `#support-nebius`.

## Gotchas

- **Promo codes usually expire,** so redeem yours early.
- Promo credits can’t be used to pay outstanding invoices.
- Spending is tracked under **Organisation → Usage**.
## Docs

- [Quickstart](https://docs.tokenfactory.nebius.com/quickstart) and [Cookbook](https://docs.tokenfactory.nebius.com/cookbook/overview)
- [API reference](https://docs.tokenfactory.nebius.com/api-reference/introduction)
- [Billing and promo codes](https://docs.tokenfactory.nebius.com/other-capabilities/billing-new)
- [Rate limits](https://docs.tokenfactory.nebius.com/ai-models-inference/rate-limits)

