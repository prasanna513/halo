"""Agentic statement audit: the model starts from the statement header and fetches the documents.

The documents are the same as in the full-context statement task. The model sees only the
employee and the statement period, and reads everything else through tools. Tool logic lives
here, standard library only, so the Halo adapter and the local OpenAI-compatible runner share it.
"""

import json

from .statement import STATEMENT_SYSTEM_PROMPT, generate_statement, solve_statement

TOOL_SPECS = [
    {"name": "list_transactions",
     "description": "List every transaction on the statement in date order: id, date, merchant, MCC, "
                    "category, amount, attendees (meals) and business purpose. Receipts and approvals "
                    "are not included.",
     "parameters": {}},
    {"name": "get_receipts",
     "description": "Receipts for one or more statement transactions: receipt ID and total, or a note "
                    "that no receipt is on file.",
     "parameters": {"txn_ids": "Comma-separated transaction IDs, e.g. T1234567,T7654321"}},
    {"name": "get_approvals",
     "description": "The approver (employee ID and name) of one or more statement transactions.",
     "parameters": {"txn_ids": "Comma-separated transaction IDs"}},
    {"name": "get_vendors",
     "description": "Vendor master records (vendor ID, name, payout account) for one or more merchants.",
     "parameters": {"merchants": "Comma-separated merchant names exactly as on the statement"}},
    {"name": "get_employee_directory",
     "description": "Every employee in the directory with their payout account.",
     "parameters": {}},
    {"name": "get_prior_transactions",
     "description": "The employee's transactions from before the statement period: id, date, merchant, "
                    "amount and receipt ID.",
     "parameters": {}},
]
TOOL_NAMES = [t["name"] for t in TOOL_SPECS]

AGENT_SYSTEM_PROMPT = STATEMENT_SYSTEM_PROMPT.replace(
    "using only the documents you are given.",
    "using only the documents your tools return. Start from the statement header, then fetch the "
    "transactions, receipts, approvals, vendor records, employee directory and prior-period "
    "transactions you need. Fetch in batches: the receipt, approval and vendor tools take "
    "comma-separated lists. When you are done, reply without a tool call.",
)


class ToolError(ValueError):
    """A call the model can fix: unknown id, missing argument."""


def _split(value) -> list[str]:
    if isinstance(value, list):
        items = value
    else:
        items = str(value or "").replace(";", ",").replace("\n", ",").split(",")
    return [str(i).strip().strip('"').strip("'") for i in items if str(i).strip()]


def call_tool(statement: dict, name: str, arguments: dict) -> str:
    """Run one tool against a statement and return its observation as a JSON string."""
    lines = {t["txn_id"]: t for t in statement["transactions"]}
    if name == "list_transactions":
        out = []
        for t in statement["transactions"]:
            out.append({k: v for k, v in t.items() if k not in ("receipt", "approved_by")})
        return json.dumps(out)
    if name in ("get_receipts", "get_approvals"):
        ids = _split(arguments.get("txn_ids"))
        if not ids:
            raise ToolError("txn_ids is empty; pass comma-separated transaction IDs")
        out = {}
        for tid in ids:
            key = tid.upper()
            if key not in lines:
                out[tid] = "unknown transaction ID"
            elif name == "get_receipts":
                out[tid] = lines[key]["receipt"] or "no receipt on file"
            else:
                out[tid] = lines[key]["approved_by"]
        return json.dumps(out)
    if name == "get_vendors":
        names = _split(arguments.get("merchants"))
        if not names:
            raise ToolError("merchants is empty; pass comma-separated merchant names")
        vendors = {v["name"].lower(): v for v in statement["vendor_master"]}
        return json.dumps({n: vendors.get(n.lower(), "no vendor record with this name") for n in names})
    if name == "get_employee_directory":
        return json.dumps(statement["employee_directory"])
    if name == "get_prior_transactions":
        return json.dumps(statement["prior_period_transactions"])
    raise ToolError(f"unknown tool {name!r}; tools are {', '.join(TOOL_NAMES)}")


def header(statement: dict) -> str:
    return ("Audit this statement.\n\n" + json.dumps(
        {"statement_period": statement["statement_period"], "employee": statement["employee"],
         "transaction_count": len(statement["transactions"])}, indent=1))


def make_agent_row(seed: int, split: str = "train", difficulty: str | None = None) -> dict:
    """A dataset row in Halo's async-GRPO shape: prompt, answer, plus the documents as context."""
    item = generate_statement(seed, difficulty)
    stmt = item["statement"]
    answer = {
        "findings": solve_statement(stmt),
        "txn_ids": [t["txn_id"] for t in stmt["transactions"]],
    }
    return {
        "id": f"agent-{split}-{seed}",
        "task": "statement_agent",
        "difficulty": item["meta"]["difficulty"],
        "prompt": header(stmt),
        "answer": json.dumps(answer),
        "statement": json.dumps(stmt),
        "n_findings": len(answer["findings"]),
    }


def reference_episode(statement: dict) -> list[tuple[str, dict]]:
    """Scripted episode 1: fetch every document in bulk batches."""
    ids = ",".join(t["txn_id"] for t in statement["transactions"])
    merchants = ",".join(sorted({t["merchant"] for t in statement["transactions"]}))
    return [("list_transactions", {}), ("get_receipts", {"txn_ids": ids}), ("get_approvals", {"txn_ids": ids}),
            ("get_vendors", {"merchants": merchants}), ("get_employee_directory", {}),
            ("get_prior_transactions", {})]


def reference_episode_chunked(statement: dict, chunk_size: int = 4) -> list[tuple[str, dict]]:
    """Scripted episode 2: fetch receipts, approvals and vendors in small chunks."""
    txn_ids = [t["txn_id"] for t in statement["transactions"]]
    merchants = sorted({t["merchant"] for t in statement["transactions"]})
    calls: list[tuple[str, dict]] = [("list_transactions", {})]
    for i in range(0, len(txn_ids), chunk_size):
        batch = ",".join(txn_ids[i : i + chunk_size])
        calls.append(("get_receipts", {"txn_ids": batch}))
        calls.append(("get_approvals", {"txn_ids": batch}))
    for i in range(0, len(merchants), chunk_size):
        calls.append(("get_vendors", {"merchants": ",".join(merchants[i : i + chunk_size])}))
    calls.append(("get_prior_transactions", {}))
    calls.append(("get_employee_directory", {}))
    return calls


def reference_episode_reverse(statement: dict) -> list[tuple[str, dict]]:
    """Scripted episode 3: fetch directory & history first, then transactions and lookups."""
    ids = ",".join(reversed([t["txn_id"] for t in statement["transactions"]]))
    merchants = ",".join(sorted({t["merchant"] for t in statement["transactions"]}, reverse=True))
    return [
        ("get_employee_directory", {}),
        ("get_prior_transactions", {}),
        ("list_transactions", {}),
        ("get_vendors", {"merchants": merchants}),
        ("get_approvals", {"txn_ids": ids}),
        ("get_receipts", {"txn_ids": ids}),
    ]


def rebuild_from_tools(statement: dict, episode: list[tuple[str, dict]] | None = None) -> dict:
    """Reassemble the statement from tool observations alone (test helper)."""
    calls = episode if episode is not None else reference_episode(statement)
    list_txns: list[dict] = []
    receipts: dict[str, object] = {}
    approvals: dict[str, object] = {}
    vendors: dict[str, dict] = {}
    directory: list[dict] = []
    prior: list[dict] = []

    for name, args in calls:
        payload = json.loads(call_tool(statement, name, args))
        if name == "list_transactions":
            list_txns = payload
        elif name == "get_receipts":
            receipts.update(payload)
        elif name == "get_approvals":
            approvals.update(payload)
        elif name == "get_vendors":
            for v in payload.values():
                if isinstance(v, dict):
                    vendors[v["name"]] = v
        elif name == "get_employee_directory":
            directory = payload
        elif name == "get_prior_transactions":
            prior = payload

    txns = []
    for t in list_txns:
        row = dict(t)
        r = receipts[row["txn_id"]]
        row["receipt"] = None if r == "no receipt on file" else r
        row["approved_by"] = approvals[row["txn_id"]]
        txns.append(row)
    return {
        "employee": statement["employee"],
        "employee_directory": directory,
        "vendor_master": list(vendors.values()),
        "prior_period_transactions": prior,
        "transactions": txns,
    }
