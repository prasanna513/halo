"""The solver's side: two read-only tools on a world's observed.db, the one system prompt (rules, not strategy), and a
runner that sends tasks to an open model through OpenRouter, at most MAX_CALLS tool calls a try.

    python -m tender_gym.harness --split train --seeds 1 2 3 --per-world 4 --samples 2 --out probe1 --budget 1.0
"""
from __future__ import annotations

import argparse
import json
import re
import os
import random
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_args, **_kwargs):
        return False

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
for env in (ROOT / ".env", ROOT.parent / "rl_procurement_fraud_detection" / ".env", ROOT.parent / "operational_agents" / ".env"):   # this folder's .env first
    load_dotenv(env)

MAX_CALLS = 12
MAX_ROWS = 20
TIME_LIMIT_S = 15
MODEL = "google/gemma-4-26b-a4b-it"
PROVIDER = {"quantizations": ["bf16"], "require_parameters": True}
NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1/"
NEBIUS_PRICE = {"Qwen/Qwen3.8-27B": (0.45, 3.00)}       # USD per 1M input, output: OpenRouter's
                                                        # listing of the Nebius host (8 Dec); Token Factory's API reports no cost
LOCK = threading.Lock()
SPENT = {"usd": 0.0}

TOOL_SPECS = [
    {"name": "run_sql", "description": "Run one read-only SQLite query on the agency's records; up to 20 rows come back, with the total. 15 seconds a query. Use aggregates, joins and LIMIT.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "One SELECT (or WITH ... SELECT) statement."}},
                    "required": ["query"], "additionalProperties": False}},
    {"name": "search_text", "description": "Search names, addresses, phones, tender titles, bid authors and subcontract scopes for text of 3+ characters. Up to 20 matches: table, row id, text.",
     "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "table": {"type": "string", "description": "Optional: only this table."}},
                    "required": ["text"], "additionalProperties": False}},
]

BRIEFS = {
    "units": "headquarters, provinces and districts; x_km, y_km place them on a map",
    "staff": "the agency's people: officers run tenders, approvers sign, requesters raise needs; HR details",
    "firms": "the registry of firms allowed to bid: kind of work, home district and province, registration date; group_name for a declared group",
    "firm_people": "owners, directors and contacts of each firm, with home address and phone",
    "schedule_rates": "the agency's published rates for standard items",
    "cost_index": "the cost index by kind of work, province and month (YYYY-MM)",
    "needs": "a ministry's request for work, with the engineer's estimate",
    "tenders": "one procedure per row: direct purchase, request for quotations (rfq), open or emergency; district (unit_id), province, officer, dates, estimate, status",
    "invitations": "firms invited to a request for quotations; asked = 1 when the firm asked to be on the list",
    "bids": "each firm's bid on a tender: price, time, upload address and file author (portal bids), status, rank (1 = winner); a paper bid is entered by the tender's officer",
    "bid_items": "the priced lines of each bid; item_code matches schedule_rates for standard items",
    "contracts": "the contract signed with each winner",
    "subcontracts": "subcontracts declared on contracts",
}

SYSTEM = """You are an investigator in the inspector-general's office for the {agency} of {country}. The agency runs public
tenders for {kinds} across {n_prov} provinces. You have read-only access to its {year} procurement records.

The rules: under ${T1:,} a need is bought as a direct purchase on one quote; from ${T1:,} to ${T2:,} by request for
quotations, inviting at least three registered firms (a registered firm that asks is invited, and counts toward the three); above ${T2:,} by open tender, which any registered firm of that kind
in the province may bid. The engineer's estimate decides the procedure; the winning price may land above or below it.
In a declared emergency, direct awards are allowed. One need is one procedure: splitting a need to
stay under a threshold is forbidden. The lowest valid bid wins. Firms of one declared group may not bid against each other.

Tools: run_sql (SQLite, up to 20 rows shown) and search_text. At most {max_calls} calls in all: a ceiling, not a target.

Tables (each also has created_by and created_at):
{tables}

How to work:
- Every claim in your report needs a query result that shows it.
- Report what in scope should be investigated as possible fraud: who, what they did, and the records that make it
  suspicious. Name only the firms and staff whose part should be investigated.
- The records also hold the ordinary running of a real market: firms that keep losing, firms that win a lot, prices that
  follow costs, clerical mistakes. Those are not findings.
- Coincidences happen in any market: one odd fact on its own is not a finding.
- If nothing in scope needs investigating, say so: an empty list is a correct answer.

Answer with one JSON object and nothing else:
{{"findings": [{{
    "summary": "<what is suspicious: who did what, how and when>",
    "parties": [{{"type": "firm" or "staff", "id": <firm_id or staff_id>, "part": "<what they did>"}}, ...],
    "red_flags": [{{"flag": "<what is suspicious>", "sql": "<the query that shows it>"}}, ...],
    "transactions": ["<tender or contract numbers involved>", ...]}}]}}
Use "findings": [] when nothing needs investigating."""

NO_CALLS_LEFT = "No tool calls left in this investigation. Give your final answer now: the JSON report, and nothing else."   # RL's refusal (halo_env)
FORCE = "You have used all your tool calls. Give your final answer now, as the JSON object described, from what you have found."


def system_prompt(world: Path) -> str:
    info = json.loads((world / "world.json").read_text())
    con = sqlite3.connect(f"file:{world / 'observed.db'}?mode=ro", uri=True)
    lines = []
    for t, b in BRIEFS.items():
        cols = [r[1] for r in con.execute(f"PRAGMA table_info({t})") if r[1] not in ("created_by", "created_at")]
        lines.append(f"- {t}: {b}. Columns: {', '.join(cols)}.")
    return SYSTEM.format(agency=info["agency"], country=info["country"], kinds=", ".join(info["kinds"]), n_prov=len(info["provinces"]),
                         year=info["year"], T1=info["T1"], T2=info["T2"], max_calls=MAX_CALLS, tables="\n".join(lines))


class Books:
    """observed.db opened read-only, with a time limit per query."""

    def __init__(self, world: Path):
        self.con = sqlite3.connect(f"file:{world / 'observed.db'}?mode=ro", uri=True, check_same_thread=False)
        self.con.execute("PRAGMA query_only = 1")

    def _limited(self, fn):
        t0 = time.time()
        self.con.set_progress_handler(lambda: 1 if time.time() - t0 > TIME_LIMIT_S else 0, 10000)
        try:
            return fn()
        finally:
            self.con.set_progress_handler(None, 0)

    def run_sql(self, query: str) -> str:
        if not isinstance(query, str):          # a model may pass an object; tell it, never crash the episode
            return "error: query must be one SQL statement as a string"
        qq = (query or "").strip().rstrip(";")
        if not qq.lower().startswith(("select", "with")) or ";" in qq:
            return "error: one SELECT statement only"
        try:
            def go():
                cur = self.con.execute(qq)
                cols = [d[0] for d in cur.description or []]
                rows = cur.fetchmany(MAX_ROWS + 1)
                more = len(rows) > MAX_ROWS
                total = MAX_ROWS + 1 + len(cur.fetchmany(5000)) if more else len(rows)
                return cols, rows[:MAX_ROWS], more, total
            cols, rows, more, total = self._limited(go)
        except sqlite3.OperationalError as e:
            return f"error: {e}" if "interrupted" not in str(e) else "error: query took longer than 15 s; narrow it"
        except sqlite3.Error as e:
            return f"error: {e}"
        out = {"columns": cols, "rows": [list(r) for r in rows]}
        if more:
            out["note"] = f"showing {MAX_ROWS} of {total} rows"
        return json.dumps(out, default=str)

    def search_text(self, text: str, table: str | None = None) -> str:
        if not isinstance(text, str) or not (table is None or isinstance(table, str)):
            return "error: text (and table, if given) must be strings"
        t = (text or "").replace('"', " ").strip()
        if len(t) < 3:
            return "error: give at least 3 characters"
        try:
            sql = "SELECT source_table, row_id, text FROM search_index WHERE search_index MATCH ?"
            args = [f'"{t}"']
            if table:
                sql += " AND source_table = ?"
                args.append(table)
            rows = self._limited(lambda: self.con.execute(sql + " LIMIT 21", args).fetchall())
        except sqlite3.Error as e:
            return f"error: {e}"
        out = {"matches": [list(r) for r in rows[:20]]}
        if len(rows) > 20:
            out["note"] = "more than 20 matches; narrow the text or name a table"
        return json.dumps(out, default=str)

    def dispatch(self, name: str, args: dict) -> str:
        if name == "run_sql":
            return self.run_sql(args.get("query", ""))
        if name == "search_text":
            return self.search_text(args.get("text", ""), args.get("table"))
        return f"error: no tool {name}"


def solve(task: dict, world: Path, model: str = MODEL, effort: str = "medium", budget: float = 1.0, temperature: float = 1.0,
          via: str = "openrouter") -> dict:
    """via="openrouter" (any model, provider pinned by PROVIDER) or "nebius" (Nebius Token Factory: its reasoning in
    reasoning_content, cost from NEBIUS_PRICE)."""
    from openai import OpenAI          # the chat-completions client, for any endpoint
    if via == "nebius":
        cl = OpenAI(base_url=NEBIUS_URL, api_key=os.environ["NEBIUS_API_KEY"], max_retries=4, timeout=300)
        extra_body = {"reasoning_effort": effort}
    else:
        cl = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"], max_retries=4, timeout=300)
        extra_body = {"provider": PROVIDER, "reasoning": {"effort": effort}, "usage": {"include": True}}
    books = Books(world)
    tools = [{"type": "function", "function": t} for t in TOOL_SPECS]
    msgs = [{"role": "system", "content": system_prompt(world)}, {"role": "user", "content": task["message"]}]
    calls, turns, trace, final, err, usd = 0, 0, [], "", None, 0.0
    ptok = ctok = 0
    thoughts = []                # the full reasoning of each assistant turn, in order (a teacher's trajectory keeps it)
    exit_reason = "answered"     # every exit the model controls is graded (an unreadable report scores below a miss); infra exits are not
    t0 = time.time()
    for _ in range(MAX_CALLS + 3):
        with LOCK:
            if SPENT["usd"] > budget:
                raise SystemExit(f"budget ${budget} reached")
        forced = calls >= MAX_CALLS
        if forced:
            msgs.append({"role": "user", "content": FORCE})
        try:
            r = cl.chat.completions.create(model=model, messages=msgs, tools=tools, tool_choice="none" if forced else "auto",
                                           temperature=temperature, max_tokens=12000, extra_body=extra_body)
        except Exception as e:                                  # noqa: BLE001
            msg = repr(e)
            if re.search(r"context|too long|maximum.*tokens|prompt is too", msg, re.I) and re.search(r"length|tokens|long", msg, re.I):
                exit_reason = "context_overflow"                # the model filled its context: its fault, graded as no report
            else:
                err = f"api: {msg[:300]}"                       # an infra failure, not a model one: left out of the group
            break
        if not getattr(r, "choices", None):
            err = f"no choices: {str(getattr(r, 'error', ''))[:300]}"
            break
        if not (r.model or "").startswith(model):
            raise SystemExit(f"STOP: asked for {model}, billed {r.model}")
        turns += 1
        um = r.usage.model_dump() if r.usage else {}
        cost = float(um.get("cost") or 0.0)
        if via == "nebius":
            pin, pout = NEBIUS_PRICE[model]
            cost = (int(um.get("prompt_tokens") or 0) * pin + int(um.get("completion_tokens") or 0) * pout) / 1e6
        ptok += int(um.get("prompt_tokens") or 0)
        ctok += int(um.get("completion_tokens") or 0)
        usd += cost
        with LOCK:
            SPENT["usd"] += cost
        m = r.choices[0].message
        tcs = list(m.tool_calls or [])
        am = {"role": "assistant", "content": m.content or ""}
        extra = m.model_extra or {}
        if extra.get("reasoning_details"):
            am["reasoning_details"] = extra["reasoning_details"]
        reasoning = extra.get("reasoning") or extra.get("reasoning_content") or ""
        thoughts.append(reasoning)
        if tcs:
            am["tool_calls"] = [{"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}} for tc in tcs]
        msgs.append(am)
        if not tcs:
            final = m.content or ""
            fin = r.choices[0].finish_reason
            trace.append({"think": reasoning[:1500], "final": True, "finish_reason": fin, "provider": getattr(r, "provider", None)})
            if fin == "length":                                  # the model ran to the token cap: graded on what it wrote
                exit_reason = "token_cap"
            elif fin in ("error", "content_filter"):            # the provider stopped it: not a verdict on the model
                err = f"final answer cut by the provider: finish_reason={fin}, {len(final)} chars"
            break
        for i, tc in enumerate(tcs):
            calls += 1
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_unparsed": tc.function.arguments}
            out = books.dispatch(tc.function.name, args) if calls <= MAX_CALLS else "error: no calls left"
            trace.append({"think": reasoning[:1500] if i == 0 else "", "tool": tc.function.name, "args": args, "result": out[:2500]})
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": out})
    return dict(task_id=task["task_id"], calls=calls, turns=turns, seconds=round(time.time() - t0, 1), usd=round(usd, 5),
                answer=final, infra_error=err, exit=exit_reason if not err else "infra", trace=trace,
                tokens=dict(prompt=ptok, completion=ctok), messages=msgs, reasoning=thoughts)


def pick(worlds: list[Path], per_world: int, seed: int = 0) -> list:
    """Per world: every task with a case, then clean tasks of other kinds, up to per_world."""
    jobs = []
    for w in worlds:
        tasks = [json.loads(l) for l in (w / "tasks.jsonl").read_text().splitlines()]
        r = random.Random(f"{seed}:{w.name}")
        case = [t for t in tasks if t["key"]["cases"]]
        clean = [t for t in tasks if not t["key"]["cases"]]
        r.shuffle(clean)
        kinds = {t["kind"] for t in case}
        clean.sort(key=lambda t: t["kind"] in kinds)
        jobs += [(w, t) for t in (case + clean)[:per_world]]
    return jobs


def main():
    from .grader import Judge, grade
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--per-world", type=int, default=4)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    worlds = [OUTPUT / a.split / f"seed{s}" for s in a.seeds]
    jobs = [(w, t, k) for w, t in pick(worlds, a.per_world) for k in range(a.samples)]
    judge = Judge()
    print(f"{len(jobs)} tries on {len(worlds)} worlds", flush=True)

    def one(w, t, k):
        out = w / "runs" / a.out / f"{t['task_id']}-k{k}.json"
        if out.exists():
            return json.loads(out.read_text())
        res = solve(t, w, model=a.model, budget=a.budget)
        g = grade(t, res["answer"], w, judge) if not res["infra_error"] else None
        d = dict(world=str(w), task=t, result=res, grade=g)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(d, indent=1, default=str))
        return d

    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one, w, t, k): (w, t, k) for w, t, k in jobs}
        for f in as_completed(futs):
            w, t, k = futs[f]
            try:
                d = f.result()
            except SystemExit as e:
                print("STOP", e, flush=True)
                break
            g = d["grade"] or {}
            r = d["result"]
            print(f"{w.name} {t['task_id']}-k{k} {t['kind']:15} case={','.join(t['key']['cases']) or '-':8} score={g.get('score')} "
                  f"found={(g.get('measures') or {}).get('found')} named={(g.get('measures') or {}).get('named')} calls={r['calls']} ${r['usd']:.4f} "
                  f"{'INFRA ' + str(r['infra_error'])[:60] if r['infra_error'] else ''}", flush=True)
    print(f"spent ${SPENT['usd']:.3f}; judge {judge.calls} calls ${judge.spent:.3f}")


if __name__ == "__main__":
    main()
