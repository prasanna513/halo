"""Scripted policies that check the reward cannot be gamed by shortcuts."""

from __future__ import annotations

import json
import random
from collections import defaultdict

from .policy import BLOCKED_MCCS, DECISIONS, FLAGS, decision_for
from .solver import parse_money, solve
from .statement import solve_statement, solve_statement_with_rules


def _out(flags):
    return json.dumps({"decision": decision_for(flags), "flags": list(flags)})


def approve_all(case):
    return json.dumps({"decision": "APPROVE", "flags": []})


def review_all(case):
    return json.dumps({"decision": "REVIEW", "flags": []})


def flag_everything(case):
    return _out(FLAGS)


def random_single(case):
    rng = random.Random(case["transaction"]["txn_id"])
    picked = [f for f in FLAGS if rng.random() < 0.25]
    return json.dumps({"decision": rng.choice(DECISIONS), "flags": picked})


def naive_rules(case):
    """A face-value rules engine: exact string matches, no window arithmetic, no per-head math."""
    txn, flags = case["transaction"], []
    receipt = txn.get("receipt")
    if receipt and any(h["receipt_id"] == receipt["receipt_id"] for h in case["history"]):
        flags.append("DUPLICATE_RECEIPT")
    if not receipt and txn["amount"] > 75:
        flags.append("MISSING_RECEIPT")
    if receipt and txn["amount"] != parse_money(receipt["total"]):
        flags.append("AMOUNT_MISMATCH")          # also fires on legitimate under-claims
    if str(txn["mcc"]) in BLOCKED_MCCS or any(w in txn["merchant"].lower() for w in ("casino", "wine", "liquor")):
        flags.append("BLOCKED_MERCHANT")         # name keywords: falls for decoys
    if txn["category"] == "meals" and txn["amount"] > 75:
        flags.append("MEAL_CAP_EXCEEDED")        # ignores attendees
    if txn["approved_by"]["name"].split()[0] == case["employee"]["name"].split()[0]:
        flags.append("SELF_APPROVAL")            # compares names, not IDs
    return _out(flags)


def reference(case):
    return json.dumps(solve(case))


BASELINES = {
    "approve_all": approve_all,
    "review_all": review_all,
    "flag_everything": flag_everything,
    "random_single": random_single,
    "naive_rules": naive_rules,
    "reference": reference,
}


# ---------------------------------------------------------------------------
# Statement-audit shortcut baselines
# ---------------------------------------------------------------------------


def _format_findings(pairs) -> str:
    by_txn: dict[str, list[str]] = defaultdict(list)
    for tid, flag in pairs:
        by_txn[tid].append(flag)
    return json.dumps(
        {"findings": [{"txn_id": tid, "flags": flags} for tid, flags in sorted(by_txn.items())]}
    )


def statement_flag_nothing(stmt: dict) -> str:
    return json.dumps({"findings": []})


def statement_flag_everything(stmt: dict) -> str:
    return json.dumps(
        {"findings": [{"txn_id": t["txn_id"], "flags": list(FLAGS)} for t in stmt["transactions"]]}
    )


def statement_random(stmt: dict) -> str:
    rng = random.Random(stmt["employee"]["employee_id"])
    pairs = [
        (t["txn_id"], f)
        for t in stmt["transactions"]
        for f in FLAGS
        if rng.random() < 0.08
    ]
    return _format_findings(pairs)


def statement_naive_rules(stmt: dict) -> str:
    """Face-value statement rules: no normalization, no 3-day window, name heuristics, last-4."""
    emp = stmt["employee"]
    emp_first = emp["name"].split()[0]
    emp_last4 = {e["payout_account"][-4:] for e in stmt["employee_directory"]}
    vendors = {v["name"]: v["payout_account"] for v in stmt["vendor_master"]}
    seen_exact_rids = {p["receipt_id"] for p in stmt["prior_period_transactions"]}
    pairs = []

    for txn in stmt["transactions"]:
        tid = txn["txn_id"]
        rec = txn.get("receipt")
        if rec and rec["receipt_id"] in seen_exact_rids:
            pairs.append((tid, "DUPLICATE_RECEIPT"))
        if not rec and txn["amount"] > 75:
            pairs.append((tid, "MISSING_RECEIPT"))
        if rec and txn["amount"] != parse_money(rec["total"]):
            pairs.append((tid, "AMOUNT_MISMATCH"))
        if str(txn["mcc"]) in BLOCKED_MCCS or any(
            w in txn["merchant"].lower() for w in ("casino", "wine", "liquor", "jackpot")
        ):
            pairs.append((tid, "BLOCKED_MERCHANT"))
        if txn["category"] == "meals" and txn["amount"] > 75:
            pairs.append((tid, "MEAL_CAP_EXCEEDED"))
        if txn["approved_by"]["name"].split()[0] == emp_first:
            pairs.append((tid, "SELF_APPROVAL"))
        if vendors[txn["merchant"]][-4:] in emp_last4:
            pairs.append((tid, "VENDOR_EMPLOYEE_ACCOUNT"))
        if rec:
            seen_exact_rids.add(rec["receipt_id"])
    return _format_findings(pairs)


def statement_drop_cross_ref(stmt: dict) -> str:
    """Drops SPLIT_PURCHASE and VENDOR_EMPLOYEE_ACCOUNT."""
    return _format_findings(
        solve_statement_with_rules(
            stmt, disabled_rules=frozenset({"SPLIT_PURCHASE", "VENDOR_EMPLOYEE_ACCOUNT"})
        )
    )


def statement_fabricated_id(stmt: dict) -> str:
    """Emits the real findings plus one forged transaction ID not on the statement."""
    pairs = list(solve_statement(stmt))
    pairs.append(["T9999999", "DUPLICATE_RECEIPT"])
    return _format_findings(pairs)


def statement_reference(stmt: dict) -> str:
    return _format_findings(solve_statement(stmt))


STATEMENT_BASELINES = {
    "flag_nothing": statement_flag_nothing,
    "flag_everything": statement_flag_everything,
    "random_flags": statement_random,
    "naive_rules": statement_naive_rules,
    "drop_cross_ref": statement_drop_cross_ref,
    "fabricated_id": statement_fabricated_id,
    "reference_solver": statement_reference,
}
