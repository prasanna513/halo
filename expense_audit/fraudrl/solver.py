"""Reference solver: applies the written policy to the visible documents only.

It never reads the generator's injected labels; the tests require it to reproduce them.
"""

from datetime import date
from decimal import Decimal

from .policy import (
    BLOCKED_MCCS,
    FLAGS,
    MEAL_CAP_PER_ATTENDEE,
    RECEIPT_REQUIRED_OVER,
    SPLIT_WINDOW_DAYS,
    decision_for,
)


def norm_id(value: str) -> str:
    return "".join(ch for ch in str(value).upper() if ch.isalnum())


def parse_money(value) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return float("".join(ch for ch in str(value) if ch.isdigit() or ch == "."))


def cents(value) -> int:
    return round(parse_money(value) * 100)


def solve(case: dict) -> dict:
    txn = case["transaction"]
    emp = case["employee"]
    flags = []
    amount = cents(txn["amount"])
    receipt = txn.get("receipt")
    txn_date = date.fromisoformat(txn["date"])

    # 1 duplicate receipt
    if receipt:
        rid = norm_id(receipt["receipt_id"])
        if any(norm_id(h["receipt_id"]) == rid for h in case["history"]):
            flags.append("DUPLICATE_RECEIPT")

    # 2 split purchase
    total = amount
    for h in case["history"]:
        days = (txn_date - date.fromisoformat(h["date"])).days
        if h["merchant"] == txn["merchant"] and 0 <= days <= SPLIT_WINDOW_DAYS:
            total += cents(h["amount"])
    if total > cents(emp["approval_limit"]):
        flags.append("SPLIT_PURCHASE")

    # 3 missing receipt / 4 amount mismatch
    if not receipt:
        if amount > cents(RECEIPT_REQUIRED_OVER):
            flags.append("MISSING_RECEIPT")
    elif amount - cents(receipt["total"]) > 1:
        flags.append("AMOUNT_MISMATCH")

    # 5 blocked merchant
    if str(txn["mcc"]) in BLOCKED_MCCS:
        flags.append("BLOCKED_MERCHANT")

    # 6 meal cap (compare in cents: amount > cap * attendees)
    if txn["category"] == "meals" and amount > cents(MEAL_CAP_PER_ATTENDEE) * int(txn["attendees"]):
        flags.append("MEAL_CAP_EXCEEDED")

    # 7 self approval
    if norm_id(txn["approved_by"]["employee_id"]) == norm_id(emp["employee_id"]):
        flags.append("SELF_APPROVAL")

    # 8 vendor account equals an employee account
    vacct = norm_id(case["vendor"]["payout_account"])
    if any(norm_id(e["payout_account"]) == vacct for e in case["employee_directory"]):
        flags.append("VENDOR_EMPLOYEE_ACCOUNT")

    return {"decision": decision_for(flags), "flags": flags}


def _decimal_money(value) -> Decimal:
    cleaned = "".join(ch for ch in str(value) if ch.isdigit() or ch in ".-")
    return Decimal(cleaned)


def independent_solve(case: dict) -> dict:
    """Independent Decimal-based rule evaluator for dual-oracle verification."""
    txn = case["transaction"]
    emp = case["employee"]
    receipt = txn.get("receipt")
    amt = _decimal_money(txn["amount"])
    d_txn = date.fromisoformat(txn["date"])
    hist = case["history"]

    hist_rids = {norm_id(h["receipt_id"]) for h in hist if h.get("receipt_id")}
    emp_accounts = {norm_id(e["payout_account"]) for e in case["employee_directory"]}

    window_spend = amt + sum(
        (
            _decimal_money(h["amount"])
            for h in hist
            if h["merchant"] == txn["merchant"]
            and 0 <= (d_txn - date.fromisoformat(h["date"])).days <= SPLIT_WINDOW_DAYS
        ),
        Decimal("0"),
    )

    predicates = {
        "DUPLICATE_RECEIPT": bool(receipt and norm_id(receipt["receipt_id"]) in hist_rids),
        "SPLIT_PURCHASE": window_spend > _decimal_money(emp["approval_limit"]),
        "MISSING_RECEIPT": (receipt is None) and amt > Decimal(str(RECEIPT_REQUIRED_OVER)),
        "AMOUNT_MISMATCH": bool(
            receipt is not None and (amt - _decimal_money(receipt["total"])) > Decimal("0.01")
        ),
        "BLOCKED_MERCHANT": str(txn["mcc"]) in BLOCKED_MCCS,
        "MEAL_CAP_EXCEEDED": bool(
            txn["category"] == "meals"
            and amt > Decimal(str(MEAL_CAP_PER_ATTENDEE)) * Decimal(int(txn["attendees"]))
        ),
        "SELF_APPROVAL": norm_id(txn["approved_by"]["employee_id"]) == norm_id(emp["employee_id"]),
        "VENDOR_EMPLOYEE_ACCOUNT": norm_id(case["vendor"]["payout_account"]) in emp_accounts,
    }
    flags = [flag for flag in FLAGS if predicates[flag]]
    return {"decision": decision_for(flags), "flags": flags}
