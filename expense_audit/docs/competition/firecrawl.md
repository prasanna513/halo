# Firecrawl
| **Amount** | **10,000 Firecrawl credits** per participant |
| **What you get** | Credits for every Firecrawl endpoint: search, scrape, crawl, map, agent, and Firecrawl Alexandria |
| **Good for** | Collecting real-world data for SFT, preference, and RL datasets, building evals, grounding rewards, and giving your model web tools during RL rollouts |
| **Support** | `#support-firecrawl` on Discord |

## 1. Claim your code

Codes are single-use and can’t be transferred. Follow the claim flow (see [[Credits]]) to get your invite code for the workspace. 

## 2. Redeem it

1. Sign up at [firecrawl.dev](https://www.firecrawl.dev/). It's free and needs no card.
1. Click your personal link from the organizers (or go to Settings > Billing > Coupons in the Firecrawl dashboard), sign in or create a free account, then paste your code and click redeem.
1. Check your balance on the [dashboard](https://www.firecrawl.dev/app).
Redeem your code by **Dec 30, 2026, 23:59 (UTC-3)**.

<image: attachment:0a3ceefe-a261-423b-a1cd-cae86477144b:1-signin.png>
<image: attachment:a6b9f73d-900b-4c2b-a484-f51db3fb7ba4:3-billing-coupons.png>
## 3. Get your API key

Create a key at [firecrawl.dev/app/api-keys](https://www.firecrawl.dev/app/api-keys) and add it to Halo's `.env` as `FIRECRAWL_API_KEY`. Never commit it.

The SDKs and the CLI read the key from your environment, not from `.env`, so also export it in the shell where you run the examples below:

```
export FIRECRAWL_API_KEY=fc-YOUR-API-KEY
```

Without a key, the SDKs fall back to a small keyless tier that doesn't use your credits.

## 4. Install

**For coding agents (Codex, Claude Code, Cursor, OpenCode):** install the Firecrawl CLI and skills, and your agent can use Firecrawl on its own.

```
npx -y firecrawl-cli@latest init --all --browser
# restart your agent afterwards

# or install the CLI yourself
npm install -g firecrawl-cli
firecrawl login --api-key fc-YOUR-API-KEY
firecrawl --status   # shows auth, concurrency, and credits left

# init already installs the Firecrawl Research Index skill. To add only that skill:
npx skills add firecrawl/skills@firecrawl-research-index
```

**MCP** (any MCP client):

```
{
  "mcpServers": {
    "firecrawl": {
      "type": "http",
      "url": "https://mcp.firecrawl.dev/v2/mcp",
      "headers": { "Authorization": "Bearer fc-YOUR-API-KEY" }
    }
  }
}
```

To sign in through your browser instead of using a key, set `"url": "https://mcp.firecrawl.dev/v2/mcp-oauth"` and remove `headers`. Your MCP client opens the sign-in page; the URL itself isn't meant to be opened in a browser.

**Python:**

```
pip install firecrawl
```

**Node:**

```
npm install firecrawl
```

## 5. Quick examples

```
from firecrawl import Firecrawl

firecrawl = Firecrawl()  # reads FIRECRAWL_API_KEY

# Search the web, and get each result as Markdown in the same call
results = firecrawl.search(
    "multi-turn function calling dataset",
    limit=5,
    scrape_options={"formats": ["markdown"], "only_main_content": True},
)

# Scrape one page
doc = firecrawl.scrape("https://example.com", formats=["markdown"])

# Crawl a docs site. Always set a limit.
job = firecrawl.crawl("https://docs.python.org/3/tutorial/", limit=50)
```

```
// save as index.mjs (or set "type": "module" in package.json), then run: node index.mjs
import { Firecrawl } from "firecrawl";

const firecrawl = new Firecrawl({ apiKey: process.env.FIRECRAWL_API_KEY });
const results = await firecrawl.search("multi-turn function calling dataset", { limit: 5 });
const doc = await firecrawl.scrape("https://example.com", { formats: ["markdown"] });
```

CLI:

```
firecrawl search "GRPO reward hacking" --categories research --limit 10
firecrawl https://example.com --only-main-content -o page.md
firecrawl crawl https://docs.python.org/3/tutorial/ --limit 50 --wait -o tutorial.json
```

## 6. Firecrawl Alexandria

Firecrawl Alexandria puts hundreds of data providers in one place, with 250M+ people, 75M+ companies, and 41M+ research papers, behind the same API key. Your agent or script finds a tool, checks its inputs and price, then runs it and gets structured data back. Useful sources for post-training include Hugging Face Hub, Stack Exchange, arXiv, Semantic Scholar, PubMed, Wikipedia, GitHub, and SEC filings.

```
# uses the `firecrawl` client from section 5
# 1. Find tools (discovery is free)
found = firecrawl.search("Stack Exchange questions with accepted answers", sources=["alexandria"], limit=5)

# 2. Check a tool's inputs and price (free)
tools = firecrawl.find_tools(providers=["stackexchange-com"], capabilities=["questions/accepted_answers"], level="tools", expand=["options"])

# 3. Run it
result = firecrawl.scrape(alexandria={
    "provider": "stackexchange-com",
    "capability": "questions/accepted_answers",
    "options": {"site": "math", "tagged": ["probability"], "pagesize": 20, "include_body": True},
})
print(result.alexandria[0].data)
```

CLI: `firecrawl search alexandria "Hugging Face datasets"` and `firecrawl scrape stackexchange-com/questions/accepted_answers --options '{"site":"math","tagged":["probability"]}'`.

**Credit costs:** discovery is free. Each tool lists its price, for example 5 credits per call for the Stack Exchange and Hugging Face Hub tools. Some providers ask an org admin to accept their terms first; the error links to the page where you do that.

**Free indexes:** the Firecrawl Research Index (41M+ papers from arXiv, PubMed, bioRxiv, and medRxiv) and the Firecrawl Government Index (US statutes, regulations, and court opinions) cost no credits. They allow up to 1,000 calls per index per day for your team.

```
papers = firecrawl.search_papers("reward hacking in RL for language models", k=10)
laws = firecrawl.gov_search("HIPAA de-identification standard", k=10)
```

## 7. Build a dataset with Firecrawl Alexandria and Firecrawl search

This script turns real Stack Exchange questions and accepted answers into chat-format SFT rows, pulls papers to ground your task and eval, and saves web pages as Markdown for grounding or synthetic data generation.

```
# pip install firecrawl
# export FIRECRAWL_API_KEY=fc-...
import json
from firecrawl import Firecrawl

firecrawl = Firecrawl()  # reads FIRECRAWL_API_KEY

# 1. Firecrawl Alexandria: real questions with their accepted answers (5 credits per call)
result = firecrawl.scrape(
    alexandria={
        "provider": "stackexchange-com",
        "capability": "questions/accepted_answers",
        "options": {"site": "math", "tagged": ["probability"], "pagesize": 20, "include_body": True},
    },
)
tool = result.alexandria[0]
if tool.error:
    raise SystemExit(f"{tool.error.code}: {tool.error.message}")

rows = []
for pair in tool.data["results"]:
    q, a = pair["question"], pair["accepted_answer"]
    rows.append({
        "messages": [
            {"role": "user", "content": f"{q['title']}\n\n{q['body_markdown']}"},
            {"role": "assistant", "content": a["body_markdown"]},
        ],
        "source_url": q["source_url"],
        "license": a["content_license"],
        "score": a["score"],
    })

# 2. Firecrawl Research Index (free): find papers to ground your task or eval
papers = firecrawl.search_papers("probability reasoning benchmark for language models", k=5)
for p in papers["results"]:
    print(p["primaryId"], p["title"])

# 3. Firecrawl search: find pages and get them as Markdown in one call
pages = firecrawl.search(
    "conditional probability worked examples",
    limit=5,
    scrape_options={"formats": ["markdown"], "only_main_content": True},
)
grounding = [
    {"url": d.metadata.source_url, "markdown": d.markdown}
    for d in pages.web
    if getattr(d, "markdown", None)  # skip results that couldn't be scraped
]

with open("train.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
with open("grounding.jsonl", "w") as f:
    for g in grounding:
        f.write(json.dumps(g) + "\n")
print(len(rows), "SFT rows,", len(grounding), "grounding pages")
```

Then:

- Page through more results with `page` to grow the set, filter by `score`, and dedupe against your eval set. Pages above 25 need a free Stack Exchange app key, passed as `key` in `options`.
- Use `grounding.jsonl` as source material for synthetic data on Token Factory or OpenRouter.
- Push to the Hub with `hf auth login`, then `hf upload YOUR_HF_USERNAME/my-dataset . --repo-type dataset --include "*.jsonl"` so your `.env` and other local files stay out of it. Keep `source_url` and `license` in every row. Stack Exchange content is CC BY-SA, so credit it in your dataset card.
## 8. Search ideas for post-training projects

- `site:huggingface.co/datasets multi-turn function calling` (tool-use SFT and RL data)
- `held-out math reasoning benchmark contamination-free` with `categories=["research"]` (fresh eval ideas)
- `Rust async error handling guide` with `categories=["developer"]` (code docs for coding SFT)
- `<library> migration guide breaking changes` with `categories=["developer"]` (up-to-date code tasks)
- `clinical practice guideline <condition>` with `categories=["pdf"]` (domain corpora for medical fine-tunes)
- CLI: `firecrawl gov "<topic>"` (US statutes and court opinions for legal QA, free)
- CLI: `firecrawl research search-papers "<method or benchmark>"` (papers and passages for citation-grounded answers, free)
- `<benchmark name> leaderboard results` with `tbs="qdr:m"` (what's state of the art this month)
- `"system prompt" agent trajectory dataset` (agentic trajectories for RL)
- `<language> grammar exercises with answers` (low-resource language SFT data)
- `site:arxiv.org synthetic data generation for instruction tuning` (data generation methods)
## Gotchas

- **Set a **`**limit**`** on every crawl.** Without one, a crawl can run up to 10,000 pages.
- **Costs:** scrape and crawl cost 1 credit per page, including pages that return 403 or 404. Search costs 2 credits per 10 results, plus 1 credit per result you scrape. JSON format adds 4 credits per page. Firecrawl Alexandria tools cost the price listed on each tool.
- **Rate limits:** redeemed credits keep your account on Free plan limits: 10 requests per minute for scrape, search, and map, 2 per minute for crawl and agent, and 2 concurrent browsers. For RL rollouts, cache results and throttle parallel tool calls.
- When you run out of credits, requests return HTTP `402`.
- Check that you're allowed to publish data you collect before you upload it as a dataset.
## Docs

- [Introduction](https://docs.firecrawl.dev/introduction)
- [Python SDK](https://docs.firecrawl.dev/sdks/python) · [Node SDK](https://docs.firecrawl.dev/sdks/node) · [CLI and skills](https://docs.firecrawl.dev/sdks/cli) · [MCP](https://docs.firecrawl.dev/mcp-server)
- [Search](https://docs.firecrawl.dev/features/search) · [Firecrawl Alexandria](https://docs.firecrawl.dev/features/alexandria) · [Research Index](https://docs.firecrawl.dev/features/research)
- [Billing and coupons](https://docs.firecrawl.dev/billing) · [Rate limits](https://docs.firecrawl.dev/rate-limits)
