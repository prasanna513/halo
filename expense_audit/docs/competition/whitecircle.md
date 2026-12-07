# WhiteCircle
| **Amount** | $500 per participant |
| **What you get** | API credits for grading agent trajectories in RL training |
| **Good for** | Policy-based rewards in GRPO runs, especially for multi-turn agents with tools |
| **Related tracks** | Best use of White Circle, and any post-training track where you need a policy-based reward |
| **Support** | `#support-whitecircle` on Discord |

## 1. Claim your credits

Codes are single-use and can’t be transferred. Follow the claim flow (see [[Credits]]) to get your invite code for the workspace. After you sign in, that workspace will already have everything you need. 

## 2. Get your API key and environment

1. Sign in on `us.whitecircle.com` if your account is in the US region and use your invite code.
1. Invite your team there.
1. Create an API key at [Settings → API keys](https://us.whitecircle.com/settings/api-keys). Keys start with `wceu-` or `wcus-`.
1. Create an environment at [Environments](https://us.whitecircle.com/environments) and note its ID.
1. Add the key to your Halo `.env`:
```
WHITECIRCLE_API_KEY=wcus-...    # or wceu-...
```

## 3. Use it in Halo

The White Circle reward is built into Halo, so there’s no extra package to install. The full walkthrough is in [[White Circle]]: creating policies, the `rewards:` config block, launching, metrics, and gotchas.

## Gotchas

- Each `whitecircle` reward term makes **one API call per completion**. A GRPO run with many rollouts adds up quickly, so check your usage after a short test run before launching a long one.
- Match the `region` in your config (`us`, the default, or `eu`) to the region of your key.
