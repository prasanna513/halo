"""Statement audit: review a whole month of an employee's spend at once.

Same eight rules as the single-transaction task, applied to every transaction on a statement.
"History" for a transaction is everything listed before it: the prior-period transactions and the
earlier lines of the statement. The answer is the set of (txn_id, flag) findings, scored by F1.
"""

import json
import random
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal

from .generator import (
    BLOCKED_MERCHANTS, CATEGORIES, DEPARTMENTS, FIRST, LAST, PURPOSES, ROLES,
    _account, _Ids, _show_account, _show_receipt_id, _show_total, _transposed,
)
from .policy import (
    BLOCKED_MCCS, FLAGS, MEAL_CAP_PER_ATTENDEE, RECEIPT_REQUIRED_OVER, SPLIT_WINDOW_DAYS,
)
from .solver import cents, norm_id

SIZES = {"easy": (8, 12), "medium": (14, 20), "hard": (22, 30)}
PRIOR = {"easy": (3, 5), "medium": (5, 8), "hard": (8, 12)}
INJECT = {"easy": (1, 3), "medium": (2, 5), "hard": (3, 7)}

STATEMENT_SYSTEM_PROMPT = None  # set below, after the policy text is assembled


def solve_statement_with_rules(
    stmt: dict, disabled_rules: frozenset[str] = frozenset()
) -> list[list[str]]:
    """Return sorted [txn_id, flag] findings, optionally disabling specific rules for ablation."""
    emp = stmt["employee"]
    limit = cents(emp["approval_limit"])
    vendors = {v["name"]: v for v in stmt["vendor_master"]}
    emp_accts = {norm_id(e["payout_account"]) for e in stmt["employee_directory"]}
    earlier = list(stmt["prior_period_transactions"])
    findings = []
    for txn in stmt["transactions"]:
        flags = []
        d = date.fromisoformat(txn["date"])
        amount = cents(txn["amount"])
        receipt = txn.get("receipt")
        if "DUPLICATE_RECEIPT" not in disabled_rules and receipt:
            rid = norm_id(receipt["receipt_id"])
            if any(e.get("receipt_id") and norm_id(e["receipt_id"]) == rid for e in earlier):
                flags.append("DUPLICATE_RECEIPT")
        if "SPLIT_PURCHASE" not in disabled_rules:
            total = amount
            for e in earlier:
                days = (d - date.fromisoformat(e["date"])).days
                if e["merchant"] == txn["merchant"] and 0 <= days <= SPLIT_WINDOW_DAYS:
                    total += cents(e["amount"])
            if total > limit:
                flags.append("SPLIT_PURCHASE")
        if not receipt:
            if "MISSING_RECEIPT" not in disabled_rules and amount > cents(RECEIPT_REQUIRED_OVER):
                flags.append("MISSING_RECEIPT")
        elif "AMOUNT_MISMATCH" not in disabled_rules and amount - cents(receipt["total"]) > 1:
            flags.append("AMOUNT_MISMATCH")
        if "BLOCKED_MERCHANT" not in disabled_rules and str(txn["mcc"]) in BLOCKED_MCCS:
            flags.append("BLOCKED_MERCHANT")
        if (
            "MEAL_CAP_EXCEEDED" not in disabled_rules
            and txn["category"] == "meals"
            and amount > cents(MEAL_CAP_PER_ATTENDEE) * int(txn["attendees"])
        ):
            flags.append("MEAL_CAP_EXCEEDED")
        if "SELF_APPROVAL" not in disabled_rules and norm_id(
            txn["approved_by"]["employee_id"]
        ) == norm_id(emp["employee_id"]):
            flags.append("SELF_APPROVAL")
        if (
            "VENDOR_EMPLOYEE_ACCOUNT" not in disabled_rules
            and norm_id(vendors[txn["merchant"]]["payout_account"]) in emp_accts
        ):
            flags.append("VENDOR_EMPLOYEE_ACCOUNT")
        findings += [[txn["txn_id"], f] for f in flags]
        earlier.append(
            {
                "date": txn["date"],
                "merchant": txn["merchant"],
                "amount": txn["amount"],
                "receipt_id": receipt["receipt_id"] if receipt else None,
            }
        )
    return sorted(findings)


def solve_statement(stmt: dict) -> list[list[str]]:
    """Return sorted [txn_id, flag] findings for every statement line."""
    return solve_statement_with_rules(stmt)


def _dec(value) -> Decimal:
    cleaned = "".join(ch for ch in str(value) if ch.isdigit() or ch in ".-")
    return Decimal(cleaned)


def independent_solve_statement(stmt: dict) -> list[list[str]]:
    """Independent Decimal + indexed lookup solver for dual-oracle verification."""
    emp = stmt["employee"]
    emp_id = norm_id(emp["employee_id"])
    limit = _dec(emp["approval_limit"])
    receipt_cap = Decimal(str(RECEIPT_REQUIRED_OVER))
    meal_cap = Decimal(str(MEAL_CAP_PER_ATTENDEE))

    emp_accts = {norm_id(e["payout_account"]) for e in stmt["employee_directory"]}
    shell_merchants = {
        v["name"] for v in stmt["vendor_master"] if norm_id(v["payout_account"]) in emp_accts
    }

    seen_receipts: set[str] = set()
    merchant_history: dict[str, list[tuple[date, Decimal]]] = defaultdict(list)
    for p in stmt["prior_period_transactions"]:
        if p.get("receipt_id"):
            seen_receipts.add(norm_id(p["receipt_id"]))
        merchant_history[p["merchant"]].append((date.fromisoformat(p["date"]), _dec(p["amount"])))

    findings: list[list[str]] = []
    for txn in stmt["transactions"]:
        tid = txn["txn_id"]
        d = date.fromisoformat(txn["date"])
        amt = _dec(txn["amount"])
        receipt = txn.get("receipt")

        if receipt and norm_id(receipt["receipt_id"]) in seen_receipts:
            findings.append([tid, "DUPLICATE_RECEIPT"])

        recent_sum = amt + sum(
            (
                prev_amt
                for prev_d, prev_amt in merchant_history[txn["merchant"]]
                if 0 <= (d - prev_d).days <= SPLIT_WINDOW_DAYS
            ),
            Decimal("0"),
        )
        if recent_sum > limit:
            findings.append([tid, "SPLIT_PURCHASE"])

        if receipt is None:
            if amt > receipt_cap:
                findings.append([tid, "MISSING_RECEIPT"])
        elif (amt - _dec(receipt["total"])) > Decimal("0.01"):
            findings.append([tid, "AMOUNT_MISMATCH"])

        if str(txn["mcc"]) in BLOCKED_MCCS:
            findings.append([tid, "BLOCKED_MERCHANT"])
        if txn["category"] == "meals" and amt > meal_cap * Decimal(int(txn["attendees"])):
            findings.append([tid, "MEAL_CAP_EXCEEDED"])
        if norm_id(txn["approved_by"]["employee_id"]) == emp_id:
            findings.append([tid, "SELF_APPROVAL"])
        if txn["merchant"] in shell_merchants:
            findings.append([tid, "VENDOR_EMPLOYEE_ACCOUNT"])

        if receipt:
            seen_receipts.add(norm_id(receipt["receipt_id"]))
        merchant_history[txn["merchant"]].append((d, amt))

    return sorted(findings)


def generate_statement(seed: int, difficulty: str | None = None) -> dict:
    rng = random.Random(seed)
    if difficulty is None:
        difficulty = rng.choices(["easy", "medium", "hard"], [0.25, 0.4, 0.35])[0]
    ids = _Ids(rng)
    names = rng.sample([(f, l) for f in FIRST for l in LAST], 9)
    role = rng.choices(list(ROLES), [0.6, 0.3, 0.1])[0]
    limit = ROLES[role]
    sub_id = ids.make("E", 4)
    employee = {"employee_id": sub_id, "name": " ".join(names[0]), "department": rng.choice(DEPARTMENTS),
                "role": role, "approval_limit": limit}
    directory = [{"employee_id": sub_id, "name": employee["name"], "acct": _account(rng, ids)}]
    approvers = []
    look = _transposed(rng, sub_id)
    if look and look not in ids.used and rng.random() < 0.7:     # decoy: same first name, transposed ID
        ids.used.add(look)
        approvers.append({"employee_id": look, "name": f"{names[0][0]} {names[1][1]}"})
    for f, l in names[2:4]:
        approvers.append({"employee_id": ids.make("E", 4), "name": f"{f} {l}"})
    for a in approvers:
        directory.append({**a, "acct": _account(rng, ids)})
    for f, l in names[4:4 + rng.randint(2, 4)]:
        directory.append({"employee_id": ids.make("E", 4), "name": f"{f} {l}", "acct": _account(rng, ids)})

    # --- the month and its plan of planted patterns ---
    start = date(2026, 1, 1) + timedelta(days=rng.randint(30, 300))
    n_lines = rng.randint(*SIZES[difficulty])
    k = rng.randint(*INJECT[difficulty])
    plan = [rng.choice(FLAGS) for _ in range(k)]
    if rng.random() < 0.12:
        plan = []                                                  # a clean statement now and then

    vendors = {}

    def vendor(merchant, shell=False, last4_of=None):
        if merchant not in vendors:
            acct = _account(rng, ids)
            if last4_of:
                acct = acct[:-4] + last4_of[-4:]
            vendors[merchant] = {"vendor_id": ids.make("V", 5), "name": merchant, "acct": acct}
        if shell:
            vendors[merchant]["acct"] = rng.choice(directory)["acct"]
        return vendors[merchant]

    def amount_for(category):
        if category == "meals":
            return None
        if category == "other":
            return round(rng.uniform(20, 300), 2)
        _, _, _, (a, b), scales = CATEGORIES[category]
        f = limit / 500 if scales else 1.0
        return round(min(rng.uniform(a, b) * f, limit * 0.4), 2)

    lines = []

    def new_line(day, category=None, merchant=None, amount=None, attendees=None, receipt=True,
                 total=None, approver=None, suggestive=False):
        category = category or rng.choices(list(CATEGORIES), [3, 2, 1, 3, 2, 2, 1])[0]
        if category == "other":
            mcc = rng.choice(sorted(BLOCKED_MCCS))
            merchant = merchant or rng.choice(BLOCKED_MERCHANTS[mcc])
        else:
            mcc, plain, sugg, _, _ = CATEGORIES[category]
            merchant = merchant or rng.choice(sugg if suggestive and sugg else plain)
        if category == "meals" and amount is not None and attendees is None:
            attendees = max(1, -(-int(amount) // int(MEAL_CAP_PER_ATTENDEE - 1)))
        if category == "meals" and amount is None:
            attendees = attendees or rng.randint(1, 6)
            amount = round(rng.uniform(12, MEAL_CAP_PER_ATTENDEE - 1) * attendees, 2)
        if amount is None:
            amount = amount_for(category)
        vendor(merchant)
        rec = None
        if receipt and (amount > RECEIPT_REQUIRED_OVER or rng.random() < 0.7):
            rec = {"receipt_id": _show_receipt_id(rng, ids.make("", 6)),
                   "total": _show_total(rng, amount if total is None else total)}
        line = {"day": day, "txn_id": ids.make("T", 7), "merchant": merchant, "mcc": mcc, "category": category,
                "amount": amount, "receipt": rec,
                "approved_by": approver or rng.choice(approvers)}
        if category == "meals":
            line["attendees"] = attendees
        if rng.random() < 0.6:
            line["business_purpose"] = rng.choice(PURPOSES["blocked" if category == "other" else category])
        lines.append(line)
        return line

    for _ in range(n_lines):
        new_line(rng.randint(0, 29))

    prior = []
    for _ in range(rng.randint(*PRIOR[difficulty])):
        m = rng.choice([m for c in CATEGORIES.values() for m in c[1]])
        vendor(m)
        prior.append({"day": -rng.randint(1, 20), "txn_id": ids.make("T", 7), "merchant": m,
                      "amount": round(rng.uniform(10, min(400, limit * 0.5)), 2),
                      "receipt_id": _show_receipt_id(rng, ids.make("", 6))})

    def base_line():
        return rng.choice([ln for ln in lines if ln["category"] != "other"])

    for p in plan:
        if p == "DUPLICATE_RECEIPT":
            src = rng.choice(lines + prior)
            rid_text = src["receipt"]["receipt_id"] if src.get("receipt") else src.get("receipt_id")
            if not rid_text:
                continue
            digits = "".join(ch for ch in rid_text if ch.isdigit())
            day = min(29, src["day"] + rng.randint(SPLIT_WINDOW_DAYS + 2, 15))
            amt = src["amount"]
            category = src.get("category") or next(c for c, v in CATEGORIES.items() if src["merchant"] in v[1] + v[2])
            ln = new_line(max(day, 0), category=category, merchant=src["merchant"], amount=amt,
                          attendees=src.get("attendees"))
            ln["receipt"] = {"receipt_id": _show_receipt_id(rng, digits), "total": _show_total(rng, amt)}
        elif p == "SPLIT_PURCHASE":
            category = rng.choice(["office_supplies", "software", "professional_services", "lodging"])
            merchant = rng.choice(CATEGORIES[category][1])
            day = rng.randint(3, 29)
            pieces = rng.randint(2, 3)
            total = limit * rng.uniform(1.05, 1.5)
            for i in range(pieces):
                new_line(day - rng.randint(0, SPLIT_WINDOW_DAYS) if i else day, category=category,
                         merchant=merchant, amount=round(min(total / pieces, limit * 0.95), 2))
        elif p == "MISSING_RECEIPT":
            ln = base_line()
            if ln["amount"] > RECEIPT_REQUIRED_OVER:
                ln["receipt"] = None
            else:
                new_line(rng.randint(0, 29), category="lodging", receipt=False,
                         amount=round(rng.uniform(120, min(480, limit * 0.8)), 2))
        elif p == "AMOUNT_MISMATCH":
            ln = base_line()
            if ln["receipt"] and ln["amount"] >= 20:
                ln["receipt"]["total"] = _show_total(rng, round(ln["amount"] * rng.uniform(0.7, 0.95), 2))
        elif p == "BLOCKED_MERCHANT":
            new_line(rng.randint(0, 29), category="other")
        elif p == "MEAL_CAP_EXCEEDED":
            att = rng.randint(1, 5)
            new_line(rng.randint(0, 29), category="meals", attendees=att,
                     amount=round(rng.uniform(MEAL_CAP_PER_ATTENDEE + 2, 140) * att, 2))
        elif p == "SELF_APPROVAL":
            base_line()["approved_by"] = {"employee_id": sub_id, "name": employee["name"]}
        elif p == "VENDOR_EMPLOYEE_ACCOUNT":
            category = rng.choice(["professional_services", "software", "office_supplies"])
            merchant = rng.choice(CATEGORIES[category][1])
            vendor(merchant, shell=True)
            new_line(rng.randint(0, 29), category=category, merchant=merchant)

    # --- decoys ---
    for _ in range(rng.randint(1, 3) + (difficulty == "hard")):
        d = rng.choice(["recurring", "under_limit", "outside_window", "underclaim", "meal_at_cap",
                        "big_meal", "suggestive", "last4"])
        if d == "recurring":
            src = base_line()
            new_line(min(29, src["day"] + rng.randint(SPLIT_WINDOW_DAYS + 3, 20)), category=src["category"],
                     merchant=src["merchant"], amount=src["amount"], attendees=src.get("attendees"))
        elif d == "under_limit":
            category = "office_supplies"
            merchant = rng.choice(CATEGORIES[category][1])
            day = rng.randint(2, 29)
            new_line(day, category=category, merchant=merchant, amount=round(limit * 0.2, 2))
            new_line(day - rng.randint(0, 2), category=category, merchant=merchant, amount=round(limit * 0.25, 2))
        elif d == "outside_window":
            category = "software"
            merchant = rng.choice(CATEGORIES[category][1])
            day = rng.randint(8, 29)
            new_line(day, category=category, merchant=merchant, amount=round(limit * 0.6, 2))
            new_line(day - SPLIT_WINDOW_DAYS - rng.randint(1, 4), category=category, merchant=merchant,
                     amount=round(limit * 0.55, 2))
        elif d == "underclaim":
            ln = base_line()
            if ln["receipt"]:
                ln["receipt"]["total"] = _show_total(rng, round(ln["amount"] + rng.uniform(3, 30), 2))
        elif d == "meal_at_cap":
            att = rng.randint(2, 6)
            new_line(rng.randint(0, 29), category="meals", attendees=att, amount=MEAL_CAP_PER_ATTENDEE * att)
        elif d == "big_meal":
            att = 6
            new_line(rng.randint(0, 29), category="meals", attendees=att,
                     amount=round(rng.uniform(65, 74.9) * att, 2))
        elif d == "suggestive":
            new_line(rng.randint(0, 29), category=rng.choice(["meals", "lodging"]), suggestive=True)
        elif d == "last4":
            category = "professional_services"
            merchant = rng.choice(CATEGORIES[category][1])
            if merchant not in vendors:
                vendor(merchant, last4_of=rng.choice(directory)["acct"])
                new_line(rng.randint(0, 29), category=category, merchant=merchant)

    # --- render ---
    lines.sort(key=lambda ln: (ln["day"], ln["txn_id"]))
    prior.sort(key=lambda ln: (ln["day"], ln["txn_id"]))

    def iso(day):
        return (start + timedelta(days=day)).isoformat()

    transactions = []
    for ln in lines:
        t = {"txn_id": ln["txn_id"], "date": iso(ln["day"]), "merchant": ln["merchant"], "mcc": ln["mcc"],
             "category": ln["category"], "amount": ln["amount"]}
        if "attendees" in ln:
            t["attendees"] = ln["attendees"]
        if "business_purpose" in ln:
            t["business_purpose"] = ln["business_purpose"]
        t["receipt"] = ln["receipt"]
        t["approved_by"] = ln["approved_by"]
        transactions.append(t)
    stmt = {
        "statement_period": f"{iso(0)} to {iso(29)}",
        "employee": employee,
        "employee_directory": sorted(
            [{"employee_id": e["employee_id"], "name": e["name"], "payout_account": _show_account(rng, e["acct"])}
             for e in directory], key=lambda e: e["employee_id"]),
        "vendor_master": sorted(
            [{"vendor_id": v["vendor_id"], "name": v["name"], "payout_account": _show_account(rng, v["acct"])}
             for v in vendors.values()], key=lambda v: v["name"]),
        "prior_period_transactions": [
            {"txn_id": p["txn_id"], "date": iso(p["day"]), "merchant": p["merchant"], "amount": p["amount"],
             "receipt_id": p["receipt_id"]} for p in prior],
        "transactions": transactions,
    }
    return {"statement": stmt, "meta": {"seed": seed, "difficulty": difficulty, "planted": plan,
                                        "n_transactions": len(transactions)}}


# ---------------------------------------------------------------------------
# Prompt, rows and grading
# ---------------------------------------------------------------------------

def _statement_policy() -> str:
    from .policy import SYSTEM_PROMPT
    rules = SYSTEM_PROMPT.split("SPEND POLICY", 1)[1].split("DECISION", 1)[0].strip()
    return (
        "You are a corporate spend auditor. You review an employee's monthly card statement against the "
        "company spend policy below, using only the documents you are given.\n\n"
        "Apply every rule to every transaction on the statement. For a given transaction, the employee's "
        "history is the prior-period transactions plus every statement transaction listed above it. "
        "Statement transactions are listed in date order.\n\n"
        "SPEND POLICY\n\n" + rules + "\n\n"
        "OUTPUT\nYou may reason first. End your reply with one JSON object and nothing after it, listing "
        "every transaction that breaks at least one rule, with all the flags that apply to it:\n"
        '{"findings": [{"txn_id": "T1234567", "flags": ["FLAG_NAME", ...]}, ...]}\n'
        'Use {"findings": []} if the statement is clean.'
    )


STATEMENT_SYSTEM_PROMPT = _statement_policy()


def make_statement_row(seed: int, split: str = "train", difficulty: str | None = None) -> dict:
    item = generate_statement(seed, difficulty)
    stmt = item["statement"]
    findings = solve_statement(stmt)
    answer = {"findings": findings, "txn_ids": [t["txn_id"] for t in stmt["transactions"]]}
    return {
        "id": f"stmt-{split}-{seed}",
        "task": "statement",
        "split": split,
        "difficulty": item["meta"]["difficulty"],
        "messages": [{"role": "system", "content": STATEMENT_SYSTEM_PROMPT},
                     {"role": "user", "content": "Audit this statement.\n\n"
                      + json.dumps(stmt, indent=1)}],
        "answer": answer,
        "ground_truth": json.dumps(answer),
        "meta": {**item["meta"], "n_findings": len(findings)},
    }
