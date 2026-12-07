"""The written spend policy: the constants the solver applies and the text the model reads."""

RECEIPT_REQUIRED_OVER = 75.00   # a receipt is required for amounts strictly above this
MEAL_CAP_PER_ATTENDEE = 75.00   # meals: amount / attendees may not exceed this
SPLIT_WINDOW_DAYS = 3           # same-merchant history this many days back (inclusive) counts
BLOCKED_MCCS = {
    "5921": "liquor stores",
    "5933": "pawn shops",
    "7273": "dating services",
    "7995": "gambling",
}

FLAGS = (
    "DUPLICATE_RECEIPT",
    "SPLIT_PURCHASE",
    "MISSING_RECEIPT",
    "AMOUNT_MISMATCH",
    "BLOCKED_MERCHANT",
    "MEAL_CAP_EXCEEDED",
    "SELF_APPROVAL",
    "VENDOR_EMPLOYEE_ACCOUNT",
)
REJECT_FLAGS = {"DUPLICATE_RECEIPT", "BLOCKED_MERCHANT", "VENDOR_EMPLOYEE_ACCOUNT"}
DECISIONS = ("APPROVE", "REVIEW", "REJECT")


def decision_for(flags) -> str:
    flags = set(flags)
    if flags & REJECT_FLAGS:
        return "REJECT"
    if flags:
        return "REVIEW"
    return "APPROVE"


_blocked = ", ".join(f"{code} ({name})" for code, name in sorted(BLOCKED_MCCS.items()))

SYSTEM_PROMPT = f"""You are a corporate spend auditor. You review one business transaction at a time \
against the company spend policy below, using only the documents you are given.

SPEND POLICY

1. DUPLICATE_RECEIPT: a receipt can be reimbursed only once. Flag it if the transaction's receipt ID \
matches the receipt ID of any transaction in the employee's history. Compare receipt IDs ignoring case, \
spaces and hyphens. The same merchant and amount with a different receipt ID is not a duplicate.
2. SPLIT_PURCHASE: purchases may not be split to stay under the approval limit. Add the transaction's \
amount to the amounts of the employee's history transactions at the same merchant dated from \
{SPLIT_WINDOW_DAYS} days before the transaction date up to the transaction date (inclusive). Flag it if \
that total is more than the employee's approval_limit.
3. MISSING_RECEIPT: flag it if there is no receipt and the amount is more than ${RECEIPT_REQUIRED_OVER:.2f}.
4. AMOUNT_MISMATCH: flag it if the claimed amount is more than the receipt total by more than $0.01. \
Claiming less than the receipt total is allowed.
5. BLOCKED_MERCHANT: merchant category codes {_blocked} are never reimbursable. Judge by the MCC only, \
not by the merchant's name.
6. MEAL_CAP_EXCEEDED: for category "meals", flag it if the amount divided by the number of attendees is \
more than ${MEAL_CAP_PER_ATTENDEE:.2f}.
7. SELF_APPROVAL: flag it if the approver's employee ID equals the submitting employee's ID. Compare IDs, \
not names.
8. VENDOR_EMPLOYEE_ACCOUNT: flag it if the vendor's payout account equals the payout account of any \
employee in the directory. Compare accounts ignoring spaces and hyphens; every character must match.

DECISION
- REJECT if any of DUPLICATE_RECEIPT, BLOCKED_MERCHANT or VENDOR_EMPLOYEE_ACCOUNT applies.
- Otherwise REVIEW if any other flag applies.
- Otherwise APPROVE.

OUTPUT
You may reason briefly first. End your reply with one JSON object and nothing after it:
{{"decision": "APPROVE" | "REVIEW" | "REJECT", "flags": [zero or more of the eight flag names]}}"""
