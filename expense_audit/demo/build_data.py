"""Build demo/data.json for the Space: five held-out statements, the reference findings with the reason for each,
and every recorded reply of the base and the trained model, graded by fraudrl.grader.

    python demo/build_data.py        # reads demo/runs_all_base.json and demo/runs_all_trained.json
"""
import json
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fraudrl.grader import grade_statement  # noqa: E402
from fraudrl.policy import MEAL_CAP_PER_ATTENDEE, RECEIPT_REQUIRED_OVER, SPLIT_WINDOW_DAYS  # noqa: E402
from fraudrl.solver import cents, norm_id  # noqa: E402
from fraudrl.statement import make_statement_row  # noqa: E402

# Chosen by demo/pick_cases.py (its rule is in that file's docstring), from replies of both models on all 100 test statements.
TITLES = {20000089: "Easy: three violations", 20000042: "Medium: four violations", 20000072: "Hard: five violations",
          20000022: "A clean statement", 20000025: "A clean statement, wrongly flagged"}
FLAG = {"DUPLICATE_RECEIPT": "Duplicate receipt", "SPLIT_PURCHASE": "Split purchase", "MISSING_RECEIPT": "Missing receipt",
        "AMOUNT_MISMATCH": "Claim above receipt", "BLOCKED_MERCHANT": "Blocked merchant", "MEAL_CAP_EXCEEDED": "Meal over cap",
        "SELF_APPROVAL": "Self-approval", "VENDOR_EMPLOYEE_ACCOUNT": "Vendor uses an employee's account"}


def money(x):
    return f"${cents(x) / 100:,.2f}"


def reasons(stmt):
    """Why each reference finding holds, in words, read from the statement itself."""
    emp, out = stmt["employee"], {}
    vendors = {v["name"]: v for v in stmt["vendor_master"]}
    accts = {norm_id(e["payout_account"]): e for e in stmt["employee_directory"]}
    earlier = list(stmt["prior_period_transactions"])
    for t in stmt["transactions"]:
        d, amt, rec = date.fromisoformat(t["date"]), cents(t["amount"]), t.get("receipt")
        if rec:
            for e in earlier:
                if e.get("receipt_id") and norm_id(e["receipt_id"]) == norm_id(rec["receipt_id"]):
                    out[(t["txn_id"], "DUPLICATE_RECEIPT")] = f'Receipt {rec["receipt_id"]} was already used on {e["date"]} (written there as {e["receipt_id"]}).'
                    break
        near = [e for e in earlier if e["merchant"] == t["merchant"] and 0 <= (d - date.fromisoformat(e["date"])).days <= SPLIT_WINDOW_DAYS]
        total = amt + sum(cents(e["amount"]) for e in near)
        if total > cents(emp["approval_limit"]):
            out[(t["txn_id"], "SPLIT_PURCHASE")] = (f'{len(near) + 1} purchases at {t["merchant"]} within {SPLIT_WINDOW_DAYS} days total {money(total / 100)}, '
                                                    f'over the {money(emp["approval_limit"])} approval limit.')
        if not rec and amt > cents(RECEIPT_REQUIRED_OVER):
            out[(t["txn_id"], "MISSING_RECEIPT")] = f'No receipt for {money(t["amount"])}; one is required above {money(RECEIPT_REQUIRED_OVER)}.'
        if rec and amt - cents(rec["total"]) > 1:
            out[(t["txn_id"], "AMOUNT_MISMATCH")] = f'Claimed {money(t["amount"])}; the receipt says {money(rec["total"])}.'
        if t["category"] == "meals" and amt > cents(MEAL_CAP_PER_ATTENDEE) * int(t["attendees"]):
            out[(t["txn_id"], "MEAL_CAP_EXCEEDED")] = f'{money(t["amount"])} for {t["attendees"]} people is {money(amt / 100 / int(t["attendees"]))} a head; the cap is {money(MEAL_CAP_PER_ATTENDEE)}.'
        if norm_id(t["approved_by"]["employee_id"]) == norm_id(emp["employee_id"]):
            out[(t["txn_id"], "SELF_APPROVAL")] = "Approved by the employee who made the purchase."
        who = accts.get(norm_id(vendors[t["merchant"]]["payout_account"]))
        if who:
            out[(t["txn_id"], "VENDOR_EMPLOYEE_ACCOUNT")] = f'{t["merchant"]} is paid into the same account as employee {who["name"]} ({who["employee_id"]}).'
        if str(t["mcc"]) and (t["txn_id"], "BLOCKED_MERCHANT") not in out and t["category"] == "other":
            out[(t["txn_id"], "BLOCKED_MERCHANT")] = f'{t["merchant"]} has merchant code {t["mcc"]}, which the policy never reimburses.'
        earlier.append({"date": t["date"], "merchant": t["merchant"], "amount": t["amount"], "receipt_id": rec["receipt_id"] if rec else None})
    return out


def side(path, stmt_seed, answer):
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    tries = []
    for r in d["runs"]:
        if r["statement_seed"] != stmt_seed or "error" in r:
            continue
        g = grade_statement(r["content"], answer)
        tries.append({"seed": r["seed"], "score": round(g["reward"], 2), "valid": g["valid"],
                      "found": sorted(set(map(tuple, g["pred"] or [])) & set(map(tuple, answer["findings"]))),
                      "missed": [list(x) for x in g["missed"]], "extra": [list(x) for x in g["extra"]],
                      "cut_off": r.get("finish_reason") == "length", "tokens": r.get("completion_tokens"),
                      "reply": r["content"], "reasoning": r.get("reasoning", "")})
    return {"model": d["model"], "tries": sorted(tries, key=lambda t: t["seed"])} if tries else None


def main():
    cases = []
    for seed, title in TITLES.items():
        row = make_statement_row(seed, "test")
        stmt = json.loads(row["messages"][1]["content"].split("\n\n", 1)[1])
        why = reasons(stmt)
        gold = [tuple(f) for f in row["answer"]["findings"]]
        missing = [g for g in gold if g not in why]
        assert not missing, f"no reason written for {missing}"
        flagged = {t for t, _ in gold}
        cases.append({
            "id": row["id"], "title": title, "difficulty": row["difficulty"],
            "employee": stmt["employee"], "period": stmt["statement_period"],
            "transactions": [{"txn_id": t["txn_id"], "date": t["date"][5:], "merchant": t["merchant"], "category": t["category"].replace("_", " "),
                              "amount": money(t["amount"]), "attendees": t.get("attendees"),
                              "receipt": (t["receipt"] or {}).get("receipt_id") or "none", "receipt_total": (t["receipt"] or {}).get("total") or "",
                              "approver": t["approved_by"]["employee_id"], "flagged": t["txn_id"] in flagged} for t in stmt["transactions"]],
            "reference": [{"txn_id": t, "flag": f, "label": FLAG[f], "why": why[(t, f)]} for t, f in gold],
            "models": {"base": side(HERE / "runs_all_base.json", seed, row["answer"]),
                       "trained": side(HERE / "runs_all_trained.json", seed, row["answer"])},
        })
    policy = make_statement_row(TITLES and next(iter(TITLES)), "test")["messages"][0]["content"]
    (HERE / "data.json").write_text(json.dumps({"flags": FLAG, "policy": policy, "cases": cases}, indent=1))
    for c in cases:
        print(c["id"], len(c["reference"]), "findings |", {k: ([t["score"] for t in v["tries"]] if v else None) for k, v in c["models"].items()})


if __name__ == "__main__":
    main()
