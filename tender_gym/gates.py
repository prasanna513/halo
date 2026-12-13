"""Gates on a built world. Any failure rebuilds the world from its next attempt (author.build).

  W1 books balance        one winner per awarded tender, contract = winning price, thresholds kept, groups bid once
  P1 every plan landed    each case has enough tenders to be a pattern, not an event
  K1 no scheme by chance  each scheme's definition, run on the whole world, hits exactly the planted cases
  T1 tasks whole or clean every task holds whole cases or none; every case has a task; enough clean tasks
"""
from __future__ import annotations

from itertools import combinations


def gate(ok: bool, detail) -> dict:
    return dict(ok=bool(ok), detail=detail)


def digits(s) -> str:
    return "".join(ch for ch in str(s or "") if ch.isdigit())[-9:]


def tie(w, a: int, b: int) -> bool:
    """A hard tie between two firms: one address, phone or upload address in common (people included)."""
    def marks(fid):
        f = next(x for x in w.firms if x["firm_id"] == fid)
        ppl = [p for p in w.people if p["firm_id"] == fid]
        addr = {f["address"].lower().replace("road", "rd").replace(".", "")} | {p["address"].lower().replace("road", "rd").replace(".", "") for p in ppl}
        ph = {digits(f["phone"])} | {digits(p["phone"]) for p in ppl}
        ips = {x["upload_ip"] for x in w.bids if x["firm_id"] == fid and x["upload_ip"]}
        return addr, ph, ips
    A, B = marks(a), marks(b)
    return any(x & y for x, y in zip(A, B))


def cover_like(w, bids_by_t) -> list:
    """(firm, the firm it always loses to): 4+ bids, no win, 80%+ of its bids lost to one firm."""
    out = []
    for f in w.firms:
        mine = [b for b in w.bids if b["firm_id"] == f["firm_id"]]
        if len(mine) < 4 or any(b["rank"] == 1 for b in mine):
            continue
        winners = {}
        for b in mine:
            win = next((x for x in bids_by_t[b["tender_id"]] if x["rank"] == 1), None)
            if win:
                winners[win["firm_id"]] = winners.get(win["firm_id"], 0) + 1
        if winners and max(winners.values()) >= 0.8 * len(mine):
            out.append((f["firm_id"], max(winners, key=winners.get)))
    return out


def run_gates(w, ks, tasks, obs) -> dict:
    out = {}
    bids_by_t = {}
    for b in w.bids:
        bids_by_t.setdefault(b["tender_id"], []).append(b)
    firm = {f["firm_id"]: f for f in w.firms}
    tend = {t["tender_id"]: t for t in w.tenders}
    con = {c["tender_id"]: c for c in w.contracts}
    bad = []
    for t in w.tenders:
        bs = bids_by_t.get(t["tender_id"], [])
        wins = [b for b in bs if b["rank"] == 1]
        if t["status"] == "awarded":
            if len(wins) != 1 or abs(con[t["tender_id"]]["value"] - wins[0]["price"]) > 0.01 or con[t["tender_id"]]["firm_id"] != wins[0]["firm_id"]:
                bad.append(("winner", t["tender_no"]))
        if t["procedure"] != "emergency":
            exp = "direct" if t["estimate"] < w.T1 else "rfq" if t["estimate"] < w.T2 else "open"
            rerun = exp == "direct" and t["procedure"] == "rfq"          # a direct quote over the limit, re-run as a quotation
            if exp != t["procedure"] and not rerun:
                bad.append(("threshold", t["tender_no"]))
            if t["procedure"] == "direct" and wins and wins[0]["price"] >= w.T1:
                bad.append(("direct over the limit", t["tender_no"]))
        groups = [firm[b["firm_id"]]["group_name"] for b in bs if firm[b["firm_id"]]["group_name"]]
        if len(groups) != len(set(groups)):
            bad.append(("group", t["tender_no"]))
        for b in bs:
            if b["reject_reason"] == "late submission" and b["submitted_at"] <= t["deadline_at"].isoformat(sep=" "):
                bad.append(("late bid before the deadline", t["tender_no"]))
            f = firm[b["firm_id"]]
            if f["registered_on"] > t["notice_date"].isoformat() or (f.get("_debarred") and t["notice_date"].month >= f["_debarred"]):
                bad.append(("eligibility", t["tender_no"]))
    out["W1"] = gate(not bad, bad[:10] or f"{len(w.tenders)} tenders, {len(w.bids)} bids")

    land = {}
    for p in w.plans:
        k = next((k for k in ks if k["case_id"] == p.case_id), None)
        n = len(k["scored"]["transactions"]) if k else 0
        if k and k["loss"]["usd"] < 0.02 * sum(x["usd"] for x in k["scored"]["transactions"]):     # a scheme costs the agency something
            land[p.case_id] = (False, f"loss {k['loss']['usd']:,.0f} under 2% of the money")
            continue
        if p.scheme == "bid_rotation":
            winners = {tr["what"].split("won by ")[1].split(" on ")[0] for tr in k["scored"]["transactions"]} if k else set()
            land[p.case_id] = (n >= 5 and len(winners) >= 2, f"{n} ring wins by {len(winners)} members")
        elif p.scheme == "cover_bids":
            cover_ids = {c["firm_id"] for c in p.covers}
            stray = [b for b in w.bids if b["firm_id"] in cover_ids and b["tender_id"] not in set(p.tenders)]
            land[p.case_id] = (n >= 4 and not stray, f"{n} favourite wins; {len(stray)} cover bids elsewhere")
        else:
            land[p.case_id] = (n >= 5, f"{n} pieces")
    out["P1"] = gate(all(v[0] for v in land.values()) and len(ks) >= 2, {k: v[1] for k, v in land.items()} | {"keys": len(ks)})

    planted_rings = {frozenset(f["firm_id"] for f in p.ring) for p in w.plans if p.scheme == "bid_rotation"}
    planted_covers = {c["firm_id"] for p in w.plans if p.scheme == "cover_bids" for c in p.covers}
    planted_needs = {tend[t]["need_id"] for p in w.plans if p.scheme == "split_purchase" for t in p.tenders}
    extra = []
    # rotation-like: three firms of one market that co-bid on 6+ tenders, each win 2+ of them, losers within 10% above on 3 in 4
    markets = {}
    for t in w.tenders:
        if t["procedure"] in ("rfq", "open"):
            markets.setdefault((t["province"], t["category"]), []).append(t["tender_id"])
    for mk, tids in markets.items():
        fs = sorted({b["firm_id"] for tid in tids for b in bids_by_t.get(tid, [])})
        for trio in combinations(fs, 3):
            together = [tid for tid in tids if set(trio) <= {b["firm_id"] for b in bids_by_t.get(tid, []) if b["status"] == "valid"}]
            if len(together) < 6:
                continue
            wins = {f: 0 for f in trio}
            close = 0
            for tid in together:
                v = {b["firm_id"]: b for b in bids_by_t[tid] if b["status"] == "valid"}
                win = next((b for b in v.values() if b["rank"] == 1), None)
                if win and win["firm_id"] in trio:
                    wins[win["firm_id"]] += 1
                    if all(1.0 < v[f]["price"] / win["price"] <= 1.10 for f in trio if f != win["firm_id"]):
                        close += 1
            if all(x >= 2 for x in wins.values()) and close >= 0.75 * len(together):
                if not any(set(trio) <= r for r in planted_rings):
                    extra.append(("rotation-like", mk, trio))
    # cover-like: a firm with 4+ bids and no win, 80%+ of them lost to one firm, and tied to that firm by address, phone or upload address
    for f, fav in cover_like(w, bids_by_t):
        if tie(w, f, fav) and f not in planted_covers:
            extra.append(("cover-like", f, fav))
    # split-like: one need bought as two or more direct purchases
    per_need = {}
    for t in w.tenders:
        if t["procedure"] == "direct" and t["status"] == "awarded":
            per_need[t["need_id"]] = per_need.get(t["need_id"], 0) + 1
    extra += [("split-like", n) for n, c in per_need.items() if c >= 2 and n not in planted_needs]
    out["K1"] = gate(not extra, extra[:6] or "only the planted cases meet a scheme's definition")

    case_ids = {k["case_id"] for k in ks}
    with_task = {c for t in tasks for c in t["key"]["cases"]}
    clean = sum(1 for t in tasks if not t["key"]["cases"])
    out["T1"] = gate(case_ids <= with_task and clean >= 5, dict(cases=sorted(case_ids), with_task=sorted(with_task), clean=clean, tasks=len(tasks)))
    return out
