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
    answer = {"findings": solve_statement(stmt)}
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
    """A scripted episode that fetches everything; used by tests to check the tools suffice."""
    ids = ",".join(t["txn_id"] for t in statement["transactions"])
    merchants = ",".join(sorted({t["merchant"] for t in statement["transactions"]}))
    return [("list_transactions", {}), ("get_receipts", {"txn_ids": ids}), ("get_approvals", {"txn_ids": ids}),
            ("get_vendors", {"merchants": merchants}), ("get_employee_directory", {}),
            ("get_prior_transactions", {})]


def rebuild_from_tools(statement: dict) -> dict:
    """Reassemble the statement from tool observations alone (test helper)."""
    obs = {name: json.loads(call_tool(statement, name, args)) for name, args in reference_episode(statement)}
    txns = []
    for t in obs["list_transactions"]:
        t = dict(t)
        r = obs["get_receipts"][t["txn_id"]]
        t["receipt"] = None if r == "no receipt on file" else r
        t["approved_by"] = obs["get_approvals"][t["txn_id"]]
        txns.append(t)
    return {"employee": statement["employee"], "employee_directory": obs["get_employee_directory"],
            "vendor_master": list(obs["get_vendors"].values()),
            "prior_period_transactions": obs["get_prior_transactions"], "transactions": txns}
