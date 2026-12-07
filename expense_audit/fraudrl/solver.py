"""Reference solver: applies the written policy to the visible documents only.

It never reads the generator's injected labels; the tests require it to reproduce them.
"""

from datetime import date

from .policy import (
    BLOCKED_MCCS,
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
