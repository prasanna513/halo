# OpenAI
| **Amount** | **$100** per participant |
| **What you get** | Credits for the OpenAI API and Codex |
| **Good for** | Data generation, labelling, and Codex as your coding agent |
| **Related tracks** | Best gpt-oss optimization, Best gpt-oss post-training |
| **Support** | `#support-openai` on Discord |

## 1. Claim your credits

Follow the claim flow (see [[Credits]]) first. OpenAI credits reach you in one of two ways, depending on what the claim page gives you.

### A. A grant to your API organization

API credits belong to an **organization** on the OpenAI API Platform. They’re separate from any ChatGPT subscription.

1. Sign up at [platform.openai.com](https://platform.openai.com/). New accounts may have to verify a phone number before creating their first API key.
1. Find your **organization ID**, which starts with `org-`, under [Settings → Organization → General](https://platform.openai.com/settings/organization/general).
1. Submit the org ID.
1. Check that the credits arrived: [Billing → Credit grants](https://platform.openai.com/settings/organization/billing/credit-grants). Make sure the right organization is selected in the org picker. You need to be an org owner to see billing.
### B. A ChatGPT credits link (for Codex)

1. Open the link and sign in to a **personal** ChatGPT account. Business and Enterprise workspaces can’t receive gifted credits, so switch to your **Personal** workspace if you have one.
1. Select **Redeem**. Each link works once.
1. Check your balance under **Settings → Usage** in ChatGPT, or at [chatgpt.com/codex/settings/usage](https://chatgpt.com/codex/settings/usage).
## 2. Create an API key

1. Go to [platform.openai.com/api-keys](https://platform.openai.com/api-keys) and click **Create new secret key**. Create the key inside a project that belongs to the organization holding your credits.
1. Add it to your Halo `.env`:
```
OPENAI_API_KEY=sk-...
```

## 3. Set up Codex

Codex is OpenAI’s coding agent, and it’s very handy for working in the Halo codebase.

```
npm install -g @openai/codex     # or: brew install --cask codex
codex
```

How you sign in decides which credits it uses:

- **ChatGPT credits (option B):** `codex login` and sign in with ChatGPT.
- **API credits (option A):** `printenv OPENAI_API_KEY | codex login --with-api-key`. Usage is billed to your API organization.
`codex login status` shows which one you’re using.

## Gotchas

- **Credits are per organization.** Requests made with a key from a different org won’t use your grant.
- **Credits expire,** usually 1 year after they’re issued, and OpenAI can’t extend them.
- When the balance runs out, requests fail with `credit_balance_exhausted`.
## Docs

- [API quickstart](https://developers.openai.com/api/docs/quickstart)
- [Reviewing usage and credits](https://help.openai.com/en/articles/10478918-reviewing-api-usage-and-costs)
- [Codex authentication](https://learn.chatgpt.com/docs/auth)
- [Codex on GitHub](https://github.com/openai/codex)
