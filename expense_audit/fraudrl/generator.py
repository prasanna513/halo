"""Synthetic spend-review cases with fraud patterns and decoys planted at known places.

A case is built clean, then 0-3 fraud patterns are injected and some decoys added: look-alikes a
careless reviewer flags but the policy allows. The answer is then re-derived from the documents
by the reference solver, and the tests require it to equal the injected labels.
"""

import random
from datetime import date, timedelta

from .policy import (
    BLOCKED_MCCS,
    FLAGS,
    MEAL_CAP_PER_ATTENDEE,
    RECEIPT_REQUIRED_OVER,
    SPLIT_WINDOW_DAYS,
)

FIRST = ["Amara", "Jonas", "Priya", "Mateo", "Lena", "Kofi", "Sofia", "Ravi", "Hana", "Diego",
         "Ingrid", "Tariq", "Mei", "Oscar", "Nadia", "Felix", "Ayesha", "Lucas", "Yara", "Tomas"]
LAST = ["Okafor", "Lindqvist", "Raman", "Vargas", "Brandt", "Mensah", "Costa", "Iyer", "Sato",
        "Moreau", "Haddad", "Novak", "Quinn", "Abara", "Kowalski", "Delgado", "Achebe", "Park"]
DEPARTMENTS = ["Sales", "Engineering", "Marketing", "Finance", "Operations", "Customer Success"]
ROLES = {"staff": 500.0, "manager": 2000.0, "director": 5000.0}

# category -> (mcc, plain merchants, suggestive-but-allowed merchants, (lo, hi), scales with limit)
CATEGORIES = {
    "meals": ("5812", ["Harbor Grill", "Saffron Table", "Blue Fern Cafe", "Olive & Ash"],
              ["Wine & Dine Bistro", "Lucky Seven Diner", "The Tipsy Fork"], None, False),
    "lodging": ("7011", ["Northgate Suites", "Parkline Hotel", "Meridian Inn"],
                ["Golden Casino Resort", "Jackpot Plaza Hotel"], (120, 480), True),
    "airfare": ("4511", ["Skyreach Airlines", "Coastal Air", "Polar Wing"], [], (150, 480), True),
    "ground_transport": ("4121", ["MetroCab", "RideLoop", "Citylink Cars"], [], (12, 90), False),
    "software": ("5734", ["Cloudlane Software", "Tasknest", "Gridwise Analytics"], [], (20, 400), True),
    "office_supplies": ("5943", ["Papertrail Supplies", "DeskCraft", "Inkwell Office"], [], (8, 250), False),
    "professional_services": ("8999", ["Brightline Advisory", "Keystone Partners", "Northfield Group"],
                              [], (200, 480), True),
}
BLOCKED_MERCHANTS = {
    "5921": ["Corner Liquor Mart", "Bottle Barn"],
    "5933": ["Quick Cash Pawn", "Gold Exchange Pawn"],
    "7273": ["MatchPoint Social", "Kindred Hearts Club"],
    "7995": ["Riverboat Gaming", "Lucky Strike Casino Floor"],
}
PURPOSES = {
    "meals": ["Client dinner", "Team lunch after quarterly review", "Working lunch with partner",
              "Offsite planning dinner"],
    "lodging": ["Hotel for customer visit", "Conference accommodation", "Site audit travel"],
    "airfare": ["Flight to customer onsite", "Flight to annual conference"],
    "ground_transport": ["Taxi to client office", "Airport transfer"],
    "software": ["Team software subscription", "Analytics tool licence"],
    "office_supplies": ["Printer paper and toner", "Desk supplies for new hires"],
    "professional_services": ["Market research engagement", "Advisory retainer"],
    "blocked": ["Client entertainment", "Team celebration", "Miscellaneous expense"],
}

PATTERN_WEIGHTS = {"easy": ([0, 1], [0.4, 0.6]),
                   "medium": ([0, 1, 2], [0.25, 0.45, 0.30]),
                   "hard": ([0, 1, 2, 3], [0.12, 0.33, 0.35, 0.20])}
DECOY_COUNTS = {"easy": (0, 1), "medium": (1, 2), "hard": (2, 4)}
HISTORY_SIZE = {"easy": (3, 5), "medium": (6, 9), "hard": (10, 15)}

DECOYS = ("recurring_charge", "split_under_limit", "split_outside_window", "underclaim",
          "small_no_receipt", "meal_at_cap", "big_group_meal", "suggestive_name",
          "approver_lookalike", "account_last4")

# Patterns and decoys that cannot share a case.
CONFLICTS = {
    "MISSING_RECEIPT": {"AMOUNT_MISMATCH", "DUPLICATE_RECEIPT", "underclaim", "small_no_receipt"},
    "AMOUNT_MISMATCH": {"underclaim", "small_no_receipt"},
    "DUPLICATE_RECEIPT": {"small_no_receipt"},
    "BLOCKED_MERCHANT": {"MEAL_CAP_EXCEEDED", "meal_at_cap", "big_group_meal", "suggestive_name"},
    "MEAL_CAP_EXCEEDED": {"meal_at_cap", "big_group_meal", "small_no_receipt"},
    "SPLIT_PURCHASE": {"split_under_limit", "small_no_receipt"},
    "SELF_APPROVAL": {"approver_lookalike"},
    "VENDOR_EMPLOYEE_ACCOUNT": {"account_last4"},
    "meal_at_cap": {"big_group_meal", "small_no_receipt"},
    "big_group_meal": {"small_no_receipt"},
    "split_under_limit": {"small_no_receipt"},
}


def _conflict(a, b):
    return b in CONFLICTS.get(a, ()) or a in CONFLICTS.get(b, ())


def _pick_compatible(rng, pool, k, chosen):
    picked = []
    for item in rng.sample(list(pool), len(pool)):
        if len(picked) == k:
            break
        if all(not _conflict(item, c) for c in chosen + picked):
            picked.append(item)
    return picked


class _Ids:
    def __init__(self, rng):
        self.rng, self.used = rng, set()

    def make(self, prefix, digits):
        while True:
            value = prefix + "".join(self.rng.choice("0123456789") for _ in range(digits))
            if value not in self.used:
                self.used.add(value)
                return value


def _account(rng, ids):
    return ids.make("US", 2) + "".join(rng.choice("0123456789") for _ in range(16))


def _show_account(rng, canonical):
    style = rng.choice(["plain", "spaced", "dashed"])
    if style == "plain":
        return canonical
    chunks = [canonical[i:i + 4] for i in range(0, len(canonical), 4)]
    return (" " if style == "spaced" else "-").join(chunks)


def _show_receipt_id(rng, digits):
    return rng.choice([f"RC-{digits}", f"RC{digits}", f"rc-{digits}", f"RC {digits}"])


def _show_total(rng, value):
    return rng.choice([f"${value:,.2f}", f"{value:.2f}", f"USD {value:,.2f}"])


def _transposed(rng, emp_id):
    digits = list(emp_id[1:])
    for _ in range(20):
        i = rng.randrange(len(digits) - 1)
        if digits[i] != digits[i + 1]:
            digits[i], digits[i + 1] = digits[i + 1], digits[i]
            return emp_id[0] + "".join(digits)
    return None


def generate(seed: int, difficulty: str | None = None) -> dict:
    rng = random.Random(seed)
    if difficulty is None:
        difficulty = rng.choices(["easy", "medium", "hard"], [0.3, 0.4, 0.3])[0]
    ids = _Ids(rng)

    counts, weights = PATTERN_WEIGHTS[difficulty]
    n_patterns = rng.choices(counts, weights)[0]
    patterns = _pick_compatible(rng, FLAGS, n_patterns, [])
    lo, hi = DECOY_COUNTS[difficulty]
    decoys = _pick_compatible(rng, DECOYS, rng.randint(lo, hi), patterns)
    P, D = set(patterns), set(decoys)

    # --- people ---
    names = rng.sample([(f, l) for f in FIRST for l in LAST], 8)
    role = rng.choices(list(ROLES), [0.6, 0.3, 0.1])[0]
    limit = ROLES[role]
    sub_id = ids.make("E", 4)
    submitter = {"employee_id": sub_id, "name": " ".join(names[0]), "department": rng.choice(DEPARTMENTS),
                 "role": role, "approval_limit": limit}
    lookalike = _transposed(rng, sub_id) if "approver_lookalike" in D else None
    if lookalike and lookalike not in ids.used:
        appr_id = lookalike
        ids.used.add(appr_id)
        appr_name = f"{names[0][0]} {names[1][1]}"      # same first name, different person
    else:
        D.discard("approver_lookalike")
        appr_id, appr_name = ids.make("E", 4), " ".join(names[1])
    directory = [{"employee_id": sub_id, "name": submitter["name"], "payout_account": _account(rng, ids)},
                 {"employee_id": appr_id, "name": appr_name, "payout_account": _account(rng, ids)}]
    for f, l in names[2:2 + rng.randint(2, 4)]:
        directory.append({"employee_id": ids.make("E", 4), "name": f"{f} {l}",
                          "payout_account": _account(rng, ids)})

    # --- category, merchant ---
    if "BLOCKED_MERCHANT" in P:
        mcc = rng.choice(sorted(BLOCKED_MCCS))
        category, merchant = "other", rng.choice(BLOCKED_MERCHANTS[mcc])
    else:
        if P & {"MEAL_CAP_EXCEEDED"} or D & {"meal_at_cap", "big_group_meal"}:
            category = "meals"
        elif "suggestive_name" in D:
            category = rng.choice(["meals", "lodging"])
        elif "small_no_receipt" in D:
            category = rng.choice(["meals", "ground_transport", "office_supplies"])
        else:
            category = rng.choices(list(CATEGORIES), [3, 2, 2, 2, 2, 2, 1])[0]
        mcc, plain, suggestive, _, _ = CATEGORIES[category]
        if "suggestive_name" in D:
            merchant = rng.choice(suggestive)
        else:
            merchant = rng.choice(plain)

    # --- amount ---
    attendees = None
    cap = MEAL_CAP_PER_ATTENDEE
    for _ in range(200):
        if category == "meals":
            attendees = rng.randint(1, 6)
            if "small_no_receipt" in D:
                attendees, per_head = 1, rng.uniform(10, 74)
            elif "MEAL_CAP_EXCEEDED" in P:
                per_head = rng.uniform(cap + 2, cap * 2)
            elif "meal_at_cap" in D:
                per_head = cap
            elif "big_group_meal" in D:
                attendees, per_head = rng.randint(5, 6), rng.uniform(cap * 0.85, cap - 0.5)
            else:
                per_head = rng.uniform(12, cap - 1)
            amount = round(per_head * attendees, 2)
        elif category == "other":
            amount = round(rng.uniform(20, 300), 2)
        else:
            _, _, _, (a, b), scales = CATEGORIES[category]
            f = limit / 500 if scales else 1.0
            amount = round(rng.uniform(a, b) * f, 2)
            if "small_no_receipt" in D:
                amount = round(rng.uniform(8, 75), 2)
        if "SPLIT_PURCHASE" in P and category not in ("meals",):
            amount = round(rng.uniform(0.4, 0.85) * limit, 2)
        ok = amount <= limit * 0.9
        if "MISSING_RECEIPT" in P and amount <= RECEIPT_REQUIRED_OVER:
            ok = False
        if "small_no_receipt" in D and amount > RECEIPT_REQUIRED_OVER:
            ok = False
        if category == "meals" and "MEAL_CAP_EXCEEDED" not in P and round(amount * 100) > round(cap * 100) * attendees:
            ok = False
        if category == "meals" and "MEAL_CAP_EXCEEDED" in P and round(amount * 100) <= round(cap * 100) * attendees:
            ok = False
        if "AMOUNT_MISMATCH" in P and amount < 20:
            ok = False
        if ok:
            break
    else:
        raise RuntimeError(f"seed {seed}: could not draw an amount")

    # --- dates and receipt ---
    txn_date = date(2026, 1, 1) + timedelta(days=rng.randint(40, 330))
    receipt = None
    receipt_digits = ids.make("", 6)
    if "MISSING_RECEIPT" in P or "small_no_receipt" in D:
        receipt = None
    elif amount > RECEIPT_REQUIRED_OVER or P & {"AMOUNT_MISMATCH", "DUPLICATE_RECEIPT"} or rng.random() < 0.6:
        total = amount
        if "AMOUNT_MISMATCH" in P:
            total = round(amount - rng.uniform(max(1.0, 0.05 * amount), 0.3 * amount), 2)
        elif "underclaim" in D:
            total = round(amount + rng.uniform(3, 40), 2)
        receipt = {"receipt_id": _show_receipt_id(rng, receipt_digits), "merchant": merchant,
                   "date": txn_date.isoformat(), "total": _show_total(rng, total)}
    else:
        D.discard("underclaim")
    if receipt is None:
        D.discard("underclaim")

    # --- history ---
    other_merchants = [m for c in CATEGORIES.values() for m in c[1] if m != merchant]
    history = []

    def add_history(days_ago, merch, amt, digits=None, receipt_text=None):
        history.append({
            "txn_id": ids.make("T", 7),
            "date": (txn_date - timedelta(days=days_ago)).isoformat(),
            "merchant": merch,
            "amount": round(amt, 2),
            "receipt_id": receipt_text or _show_receipt_id(rng, digits or ids.make("", 6)),
        })

    hlo, hhi = HISTORY_SIZE[difficulty]
    for _ in range(rng.randint(hlo, hhi)):
        add_history(rng.randint(1, 45), rng.choice(other_merchants), rng.uniform(10, min(limit * 0.6, 400)))

    if "DUPLICATE_RECEIPT" in P:
        dup_amount = amount if rng.random() < 0.7 else amount * rng.uniform(0.9, 1.0)
        add_history(rng.randint(SPLIT_WINDOW_DAYS + 3, 40), merchant, dup_amount,
                    receipt_text=_show_receipt_id(rng, receipt_digits))
    if "SPLIT_PURCHASE" in P:
        need = limit - amount
        extra = rng.uniform(5, max(6.0, 0.25 * limit))
        pieces = max(rng.randint(1, 2), -(-(need + extra) // (0.9 * limit)))
        share = (need + extra) / pieces
        for _ in range(int(pieces)):
            add_history(rng.randint(0, SPLIT_WINDOW_DAYS), merchant, share)
    if "split_under_limit" in D:
        room = limit - amount
        if room > 15:
            add_history(rng.randint(0, SPLIT_WINDOW_DAYS), merchant, rng.uniform(5, room - 5))
        else:
            D.discard("split_under_limit")
    if "split_outside_window" in D:
        low = max(5.0, limit - amount + 5)
        add_history(rng.randint(SPLIT_WINDOW_DAYS + 1, SPLIT_WINDOW_DAYS + 5), merchant,
                    rng.uniform(low, limit * 0.95) if low < limit * 0.95 else limit * 0.9)
    if "recurring_charge" in D:
        add_history(rng.randint(SPLIT_WINDOW_DAYS + 5, 31), merchant, amount)
    history.sort(key=lambda h: h["date"], reverse=True)

    # --- approver ---
    if "SELF_APPROVAL" in P:
        approved_by = {"employee_id": sub_id, "name": submitter["name"]}
    else:
        approved_by = {"employee_id": appr_id, "name": appr_name}

    # --- vendor ---
    vendor_acct = _account(rng, ids)
    if "VENDOR_EMPLOYEE_ACCOUNT" in P:
        vendor_acct = rng.choice(directory)["payout_account"]
    elif "account_last4" in D:
        target = rng.choice(directory)["payout_account"]
        vendor_acct = _account(rng, ids)[:-4] + target[-4:]
    vendor = {"vendor_id": ids.make("V", 5), "name": merchant,
              "payout_account": _show_account(rng, vendor_acct),
              "onboarded": (txn_date - timedelta(days=rng.randint(20, 900))).isoformat()}
    for e in directory:
        e["payout_account"] = _show_account(rng, e["payout_account"])
    rng.shuffle(directory)

    transaction = {
        "txn_id": ids.make("T", 7),
        "date": txn_date.isoformat(),
        "merchant": merchant,
        "mcc": mcc,
        "category": category,
        "amount": amount,
        "currency": "USD",
        "business_purpose": rng.choice(PURPOSES["blocked" if category == "other" else category]),
        "receipt": receipt,
        "approved_by": approved_by,
    }
    if category == "meals":
        transaction["attendees"] = attendees

    case = {
        "transaction": transaction,
        "employee": submitter,
        "employee_directory": directory,
        "vendor": vendor,
        "history": history,
    }
    meta = {"seed": seed, "difficulty": difficulty,
            "injected": sorted(P, key=FLAGS.index), "decoys": sorted(D)}
    return {"case": case, "meta": meta}
