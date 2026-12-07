"""Scripted policies that check the reward cannot be gamed by shortcuts."""

import json

from .policy import BLOCKED_MCCS, FLAGS, decision_for
from .solver import parse_money, solve


def _out(flags):
    return json.dumps({"decision": decision_for(flags), "flags": list(flags)})


def approve_all(case):
    return json.dumps({"decision": "APPROVE", "flags": []})


def review_all(case):
    return json.dumps({"decision": "REVIEW", "flags": []})


def flag_everything(case):
    return _out(FLAGS)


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


BASELINES = {"approve_all": approve_all, "review_all": review_all, "flag_everything": flag_everything,
             "naive_rules": naive_rules, "reference": reference}
