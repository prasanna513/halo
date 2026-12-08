"""Ground the expense_audit spend policy against real-world T&E and MCC standards via Firecrawl.

Queries Firecrawl's v2 /search endpoint for authoritative public documentation on:
  1. IRS $75 receipt threshold for business expenses (Pub 463 / accountable plans)
  2. Merchant Category Codes (MCCs 5921, 5933, 7273, 7995) for restricted spend
  3. Corporate T&E audit controls (split purchases, duplicate receipts, shell vendors, self-approval)

Saves structured markdown excerpts and provenance metadata to
`expense_audit/data/firecrawl_policy_grounding.json` so the policy rules and evaluation
criteria are grounded in real-world corporate audit standards.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


def load_dotenv(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.exists():
        return env
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        env[k.strip()] = v.strip().strip("'\"")
    return env


QUERIES = [
    {
        "topic": "irs_receipt_threshold",
        "policy_rule": "MISSING_RECEIPT ($75 threshold)",
        "query": "IRS $75 receipt requirement business expense accountable plan Publication 463",
        "limit": 3,
    },
    {
        "topic": "blocked_mcc_codes",
        "policy_rule": "BLOCKED_MERCHANT (MCC 5921, 5933, 7273, 7995)",
        "query": "Merchant Category Code MCC 5921 5933 7995 corporate card restricted spend",
        "limit": 3,
    },
    {
        "topic": "split_purchase_and_shell_vendor_audit",
        "policy_rule": "SPLIT_PURCHASE, DUPLICATE_RECEIPT, VENDOR_EMPLOYEE_ACCOUNT, SELF_APPROVAL",
        "query": "corporate procurement card audit split purchase duplicate receipt shell vendor bank account match",
        "limit": 3,
    },
]


def firecrawl_search(api_key: str, query: str, limit: int = 3) -> dict:
    payload = {
        "query": query,
        "limit": limit,
        "scrapeOptions": {
            "formats": ["markdown"],
            "onlyMainContent": True,
        },
    }
    req = urllib.request.Request(
        "https://api.firecrawl.dev/v2/search",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent.parent / "data" / "firecrawl_policy_grounding.json"),
    )
    parser.add_argument(
        "--env-file",
        default=str(Path(__file__).resolve().parents[2] / ".env"),
    )
    args = parser.parse_args()

    dotenv = load_dotenv(Path(args.env_file))
    api_key = os.environ.get("FIRECRAWL_API_KEY") or dotenv.get("FIRECRAWL_API_KEY")
    if not api_key:
        raise SystemExit("FIRECRAWL_API_KEY not found in environment or .env")

    records = []
    total_docs = 0
    for q in QUERIES:
        t0 = time.time()
        try:
            res = firecrawl_search(api_key, q["query"], limit=q["limit"])
            raw_items = res.get("data", [])
            if isinstance(raw_items, dict):
                raw_items = raw_items.get("web", [])
            docs = []
            for item in raw_items:
                md = (item.get("markdown") or item.get("description") or "").strip()
                docs.append(
                    {
                        "url": item.get("url", ""),
                        "title": item.get("title", ""),
                        "description": item.get("description", ""),
                        "markdown_excerpt": md[:2500],
                        "markdown_chars": len(md),
                    }
                )
            total_docs += len(docs)
            records.append(
                {
                    "topic": q["topic"],
                    "policy_rule": q["policy_rule"],
                    "query": q["query"],
                    "elapsed_sec": round(time.time() - t0, 2),
                    "num_results": len(docs),
                    "documents": docs,
                }
            )
            print(f"[firecrawl] {q['topic']}: {len(docs)} docs ({time.time() - t0:.1f}s)")
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:300]
            raise SystemExit(f"Firecrawl HTTP {e.code} on {q['topic']}: {body}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_obj = {
        "source": "firecrawl_v2_search",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_queries": len(QUERIES),
        "total_documents": total_docs,
        "topics": records,
    }
    out_path.write_text(json.dumps(out_obj, indent=2))
    print(f"Saved {total_docs} grounded policy documents -> {out_path}")


if __name__ == "__main__":
    main()
