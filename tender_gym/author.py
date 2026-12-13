"""The author: from a seed, a world with two or three planted cases, their answer keys, and about ten tasks.

    python -m tender_gym.author --train 48 --test 12          # build the worlds in output/train/seed<N>, output/test/seed<N>

One seed, one world: no model takes part. A world whose gates fail is built again from its next attempt.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .schemes import GENERAL, SCHEMES
from .world import World, base, noise, number_tenders, run_bidding, write

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
MONTHS = "January February March April May June July August September October November December".split()


# ------------------------------------------------------------------------------------------------ casting
def cast(w: World) -> list:
    r = w.r("mix")
    kinds = r.sample(["rotation", "cover", "split"], 2)
    if r.random() < 0.5:
        kinds.append(r.choice(["rotation", "cover", "split"]))
    plans, used = [], set()
    for i, k in enumerate(kinds, start=1):
        p = SCHEMES[k](f"C{i:02d}", w)
        if p.cast(w, used):
            plans.append(p)
    return plans


def finalize_ids(w: World):
    """Firms and their people are numbered by registration date, as a registry would: a firm set up for a scheme gets
    the id its registration date gives it, not the last one."""
    order = sorted(w.firms, key=lambda f: (f["registered_on"], f["firm_id"]))
    fmap = {f["firm_id"]: i for i, f in enumerate(order, start=1)}
    for f in order:
        f["reg_no"] = f"R-{int(f['registered_on'][2:4]):02d}{fmap[f['firm_id']]:05d}"
    for f in w.firms:
        f["firm_id"] = fmap[f["firm_id"]]
        if f.get("_dup"):
            f["_dup"] = fmap[f["_dup"]]
    w.firms.sort(key=lambda f: f["firm_id"])
    for rows in (w.people, w.bids, w.invitations, w.contracts, w.subcontracts, w.honest):
        for x in rows:
            x["firm_id"] = fmap[x["firm_id"]]
    for e in w.events:
        if e["table_name"] == "firms":
            e["row_id"] = fmap[e["row_id"]]
    w.people.sort(key=lambda p: (p["firm_id"], p["person_id"]))
    pmap = {p["person_id"]: i for i, p in enumerate(w.people, start=1)}
    for p in w.people:
        p["person_id"] = pmap[p["person_id"]]
    for pl in w.plans:
        for att in ("relatives",):
            if hasattr(pl, att):
                setattr(pl, att, tuple(pmap[x] for x in getattr(pl, att)))
    w._fmap, w._pmap = fmap, pmap


def make(seed: int, split: str, attempt: int = 0) -> World:
    w = base(seed, split, attempt)
    w.plans = cast(w)
    number_tenders(w)
    need = {n["need_id"]: n for n in w.needs}
    for t in w.tenders:
        tag = need[t["need_id"]]["_tag"]
        if tag == "rush" and not t["_plan"]:
            w.event("year_end_rush", "tenders", t["tender_id"], "a small year-end purchase for its own need, under the threshold as the rules allow")
        elif tag == "flood":
            w.event("emergency", "tenders", t["tender_id"], f"an emergency direct award under {t['emergency_ref']}, as the rules allow")
    run_bidding(w)
    noise(w)
    finalize_ids(w)
    near_misses(w)
    return w


def near_misses(w: World):
    """Honest firms that look like covers (always losing to one firm) are on file as normal running, with why."""
    from .gates import cover_like, tie
    bids_by_t = {}
    for b in w.bids:
        bids_by_t.setdefault(b["tender_id"], []).append(b)
    covers = {c["firm_id"] for p in w.plans if p.scheme == "cover_bids" for c in p.covers}
    name = {f["firm_id"]: f["name"] for f in w.firms}
    for f, fav in cover_like(w, bids_by_t):
        if f not in covers and not tie(w, f, fav):
            w.event("honest_loser", "firms", f, f"{name[f]} lost all its bids, most to {name[fav]} (firm {fav}), a stronger firm in its market; no tie between them")


# ------------------------------------------------------------------------------------------------ the answer keys
def q(con: sqlite3.Connection, sql: str, keep: int = 6) -> dict:
    cur = con.execute(sql)
    rows = cur.fetchall()
    return {"columns": [d[0] for d in cur.description], "rows": [list(x) for x in rows[:keep]], "total": len(rows)}


# ------------------------------------------------------------------------------------------------ the key's signals
# A case's red flags are of two kinds. A pattern is behaviour honest firms can also show (wins that rotate, firms that
# keep losing, buys just under a threshold); a link is what ties the case together and honest activity does not leave
# (a hidden tie between bidders, one need bought in pieces). The grader gives full credit to a finding whose queries
# show both kinds, half to one kind, and none to a finding that shows neither.
def _addr(a) -> str:
    return re.sub(r"\b(unit|yard|suite)\b", "#", str(a or "").lower().replace("road", "rd").replace(".", "").replace(",", "")).strip()


def _phone(p) -> str:
    return re.sub(r"\D", "", str(p or ""))[-9:]     # the same number written another way (N6), a country code included


def link_flags(parties: list, obs: sqlite3.Connection) -> list:
    """The hidden ties between a case's firms as the records show them, read from observed.db: a value (address, phone,
    upload address) used only by the case's own firms, a bid file written by a person listed only at another of its firms,
    or a subcontract between them. Returns [(flag, sql)], one per kind of tie found; each flag names the value."""
    S = [x["id"] for x in parties if x["kind"] == "firm"]
    if len(S) < 2:
        return []
    ids = ", ".join(map(str, S))
    name = {f: n for f, n in obs.execute("SELECT firm_id, name FROM firms")}
    users: dict = {}
    def use(kind, val, f, raw, holder):
        if val:
            users.setdefault((kind, val), {}).setdefault(f, []).append((raw, holder))
    for f, a, p in obs.execute("SELECT firm_id, address, phone FROM firms"):
        use("addr", _addr(a), f, a, "the firm")
        use("phone", _phone(p), f, p, "the firm")
    people: dict = {}
    for f, n, role, a, p in obs.execute("SELECT firm_id, name, role, address, phone FROM firm_people"):
        use("addr", _addr(a), f, a, f"its {role} {n}")
        use("phone", _phone(p), f, p, f"its {role} {n}")
        people.setdefault(f, {})[n] = role
    for f, ip in obs.execute("SELECT DISTINCT firm_id, upload_ip FROM bids WHERE upload_ip IS NOT NULL"):
        use("ip", ip, f, ip, "its bids")
    inside = lambda kind: sorted(v for (k, v), fs in users.items() if k == kind and len(fs) >= 2 and set(fs) <= set(S))
    def held(kind, v):
        fs = users[(kind, v)]
        return "; ".join(f"{name[f]}: " + ", ".join(sorted({h for _, h in fs[f]})) + f" ({fs[f][0][0]})" for f in sorted(fs))
    out = []
    shared = inside("addr")
    if shared:
        out.append(("One address held at several of these firms: " + " | ".join(held("addr", v) for v in shared[:3]),
                    f"SELECT 'firm' AS row, firm_id, name, NULL AS role, address FROM firms WHERE firm_id IN ({ids}) "
                    f"UNION ALL SELECT 'person', firm_id, name, role, address FROM firm_people WHERE firm_id IN ({ids}) ORDER BY address"))
    shared = inside("phone")
    if shared:
        out.append(("One phone number held at several of these firms, written in different ways: " + " | ".join(held("phone", v) for v in shared[:3]),
                    f"SELECT 'firm' AS row, firm_id, name, NULL AS role, phone FROM firms WHERE firm_id IN ({ids}) "
                    f"UNION ALL SELECT 'person', firm_id, name, role, phone FROM firm_people WHERE firm_id IN ({ids}) ORDER BY phone"))
    shared = inside("ip")
    if shared:
        out.append(("Bids of several of these firms uploaded from one address: " + " | ".join(f"{v} ({', '.join(name[f] for f in sorted(users[('ip', v)]))})" for v in shared[:3]),
                    f"SELECT t.tender_no, b.firm_id, b.upload_ip, b.submitted_at, b.price, b.rank FROM bids b JOIN tenders t USING (tender_id) "
                    f"WHERE b.upload_ip IN ({', '.join(repr(v) for v in shared)}) ORDER BY t.tender_no, b.submitted_at"))
    written = []
    for f in S:
        for (author,) in obs.execute("SELECT DISTINCT file_author FROM bids WHERE firm_id = ? AND file_author IS NOT NULL", (f,)):
            src = [g for g in S if g != f and author in people.get(g, {})]
            if src and author not in people.get(f, {}):
                written.append(f"{name[f]}'s bids name {name[src[0]]}'s {people[src[0]][author]} {author} as author")
    if written:
        out.append(("Bid files written by a person listed at another of these firms: " + "; ".join(sorted(set(written))[:3]),
                    f"SELECT b.firm_id, b.file_author, COUNT(*) AS bids, p.firm_id AS author_listed_at, p.role FROM bids b "
                    f"LEFT JOIN firm_people p ON p.name = b.file_author AND p.firm_id IN ({ids}) WHERE b.firm_id IN ({ids}) GROUP BY 1, 2, 4 ORDER BY 1"))
    general = {sc for scs in GENERAL.values() for sc in scs}          # honest subcontracts between firms are specialist work
    subs = [x for x in obs.execute(f"SELECT c.firm_id, s.firm_id, s.scope FROM subcontracts s JOIN contracts c USING (contract_id) "
                                   f"WHERE c.firm_id IN ({ids}) AND s.firm_id IN ({ids})") if x[2] in general]
    if subs:
        out.append(("Winners subcontract general work to firms that bid against them: " + "; ".join(sorted({f"{name[a]} to {name[b]} ({sc})" for a, b, sc in subs})[:3]),
                    f"SELECT c.contract_no, c.firm_id AS winner, s.firm_id AS sub, s.share_pct, s.scope FROM subcontracts s JOIN contracts c USING (contract_id) "
                    f"WHERE c.firm_id IN ({ids}) AND s.firm_id IN ({ids}) AND s.scope IN ({', '.join(repr(x) for x in sorted(general))})"))
    return out


SPLIT_P1 = "Repeated direct purchases under the threshold from one firm, by one officer"


def split_p1_sql(T1: int) -> str:
    return (f"SELECT t.officer_id, b.firm_id, COUNT(*) AS n, SUM(b.price) AS total, ROUND(MIN(b.price) / {T1}.0, 2) AS lowest_vs_threshold FROM tenders t "
            f"JOIN bids b ON b.tender_id = t.tender_id AND b.rank = 1 WHERE t.procedure = 'direct' AND b.price < {T1} GROUP BY 1, 2 HAVING n >= 3 ORDER BY n DESC")


def split_flags(T1: int, officer: int, firm: int, tender_nos: list) -> list:
    """A split's signals, each query on the case's own officer and firm. No "rates above the schedule" signal: the pieces'
    item rates sit at the schedule in 38 of 52 cases (measured 8 Dec 2026), so the records do not show it."""
    return [("pattern", SPLIT_P1, split_p1_sql(T1)),
            ("link", "Several direct purchases for one need",
             f"SELECT t.need_id, n.title, n.estimate, COUNT(*) AS pieces, SUM(b.price) AS paid, GROUP_CONCAT(t.tender_no) AS tenders FROM tenders t "
             f"JOIN needs n USING (need_id) JOIN bids b ON b.tender_id = t.tender_id AND b.rank = 1 WHERE t.officer_id = {officer} AND b.firm_id = {firm} "
             f"AND t.procedure = 'direct' GROUP BY t.need_id HAVING pieces >= 2 ORDER BY pieces DESC")]


ROT_PATTERNS = ("Wins rotate among the same few firms in this market",
                "On tenders where several of them bid, the losers sit a few percent above the winner")


def cover_patterns(fav: int, covers: list) -> list:
    cids = ", ".join(map(str, covers))
    return [("pattern", "The covers never win",
             f"SELECT b.firm_id, f.name, f.registered_on, COUNT(*) AS bids, SUM(b.rank = 1) AS wins FROM bids b JOIN firms f USING (firm_id) "
             f"WHERE b.firm_id IN ({cids}) GROUP BY b.firm_id"),
            ("pattern", "The covers bid only on the favourite's tenders",
             f"SELECT b.firm_id, COUNT(*) AS bids, SUM(b.tender_id IN (SELECT tender_id FROM bids WHERE firm_id = {fav})) AS with_favourite "
             f"FROM bids b WHERE b.firm_id IN ({cids}) GROUP BY b.firm_id"),
            ("pattern", "The covers always bid above the favourite",
             f"SELECT t.tender_no, b.firm_id, b.price, v.price AS favourite_price, b.rank FROM bids b JOIN bids v ON v.tender_id = b.tender_id "
             f"AND v.firm_id = {fav} JOIN tenders t ON t.tender_id = b.tender_id WHERE b.firm_id IN ({cids}) ORDER BY t.notice_date")]

def keys(w: World, obs: sqlite3.Connection) -> list:
    tend = {t["tender_id"]: t for t in w.tenders}
    con_by_t = {c["tender_id"]: c for c in w.contracts}
    firm = {f["firm_id"]: f for f in w.firms}
    honest = {}
    for h in w.honest:
        honest.setdefault(h["tender_id"], []).append(h)
    out = []
    for p in w.plans:
        trans, loss = [], 0.0
        if p.scheme in ("bid_rotation", "cover_bids"):
            parties = [p.fav] + p.covers if p.scheme == "cover_bids" else list(p.ring)
            winners = {f["firm_id"] for f in ([p.fav] if p.scheme == "cover_bids" else p.ring)}
            for tid in p.tenders:
                c = con_by_t.get(tid)
                if not c or c["firm_id"] not in winners:
                    continue
                hs = [h["honest_price"] for h in honest.get(tid, []) if h["honest_status"] == "valid"]
                fair = min(hs) if hs else c["value"] / 1.15
                loss += max(0.0, c["value"] - fair)
                t = tend[tid]
                trans.append(dict(ids=[t["tender_no"], c["contract_no"]], usd=c["value"],
                                  what=f"{t['tender_no']} {t['title']}, won by {firm[c['firm_id']]['name']} on {t['deadline_at'].date()}, {c['value']:,.0f}"))
            scored_parties = [dict(kind="firm", id=f["firm_id"], name=f["name"]) for f in parties]
        else:
            for tid in p.tenders:
                c = con_by_t[tid]
                t = tend[tid]
                trans.append(dict(ids=[t["tender_no"], c["contract_no"]], usd=c["value"],
                                  what=f"{t['tender_no']} {t['title']}, direct purchase from {p.firm['name']} on {t['notice_date']}, {c['value']:,.0f}"))
            loss = sum(x["usd"] for x in trans) - getattr(p, "fair_total", 0.0)
            scored_parties = [dict(kind="staff", id=p.officer["staff_id"], name=p.officer["name"]), dict(kind="firm", id=p.firm["firm_id"], name=p.firm["name"])]
        if not trans:
            continue
        k = explain(w, p, trans, loss, scored_parties, obs, tend, firm)
        out.append(k)
    return out


def explain(w: World, p, trans, loss, parties, obs, tend, firm) -> dict:
    tot = sum(t["usd"] for t in trans)
    ids = ", ".join(str(x["id"]) for x in parties if x["kind"] == "firm")
    names = ", ".join(x["name"] for x in parties)
    if p.scheme == "bid_rotation":
        prov, kind = p.province, p.kind
        desc = f"{len(p.ring)} {kind} firms in {prov} took turns winning {len(trans)} tenders; the others bid cover {p.band[0]:.0%}-{p.band[1]:.0%} above the turn's winner."
        why = (f"The ring gained the wins at about {p.markup:.2f} times its honest price. On purpose: the wins rotate among the same firms, the "
               f"losers sit in a narrow band just above the winner" + "".join({
                   "one_author": ", one person's name is the author on several members' bid files",
                   "one_ip": ", several members' bids were uploaded from one address minutes apart",
                   "shared_address": ", one member is registered at another member's yard",
                   "relatives": ", a member's director shares a surname and home with another member's owner",
                   "subcontracts": ", winners subcontract general work to members that lost"}[t] for t in p.tells) + ".")
        flags = [
            ("pattern", ROT_PATTERNS[0],
             f"SELECT f.firm_id, f.name, COUNT(*) AS bids, SUM(b.rank = 1) AS wins, ROUND(AVG(CASE WHEN b.rank = 1 THEN b.price / t.estimate END), 2) AS win_vs_estimate "
             f"FROM bids b JOIN tenders t USING (tender_id) JOIN units u ON u.unit_id = t.unit_id JOIN firms f ON f.firm_id = b.firm_id "
             f"WHERE u.province = '{prov}' AND t.category = '{kind}' AND t.procedure IN ('rfq', 'open') GROUP BY f.firm_id ORDER BY wins DESC"),
            ("pattern", ROT_PATTERNS[1],
             f"SELECT t.tender_no, t.notice_date, b.firm_id, b.price, b.rank FROM bids b JOIN tenders t USING (tender_id) "
             f"WHERE b.firm_id IN ({ids}) AND t.category = '{kind}' ORDER BY t.notice_date, b.price")]
        others = [dict(kind="staff", id=sid, name=w.staff[sid - 1]["name"], role=w.staff[sid - 1]["title"], part="Ran the tenders and awarded them to the lowest valid bid.",
                       why_not_named="Normal tendering: the lowest bid won.") for sid in sorted({tend[t]["officer_id"] for t in p.tenders})]
        summ = f"{names} bid as a ring on {kind} in {prov}, winning {len(trans)} tenders in turn from {MONTHS[p.start - 1]} to {MONTHS[p.end - 1]}."
    elif p.scheme == "cover_bids":
        cids = ", ".join(str(c["firm_id"]) for c in p.covers)
        desc = f"{p.fav['name']} won {len(trans)} {p.kind} tenders in {p.province} against {len(p.covers)} firm(s) registered to bid cover for it."
        why = (f"{p.fav['name']} gained the wins at up to {p.markup:.2f} times its honest price when only its covers faced it. On purpose: the covers "
               f"bid only on its tenders, always above it, have never won anything, and are tied to it" + "".join({
                   "director_at_owner_home": " (a cover's director lives at the favourite's owner's address)",
                   "contact_phone": " (a cover's contact phone is the favourite's number)",
                   "shared_surname": " (a cover's director shares the favourite owner's surname)",
                   "one_ip": " (covers uploaded from the favourite's address minutes after it)"}[t] for t in p.tells) + ".")
        flags = cover_patterns(p.fav["firm_id"], [c["firm_id"] for c in p.covers])
        others = [dict(kind="staff", id=sid, name=w.staff[sid - 1]["name"], role=w.staff[sid - 1]["title"], part="Ran the tenders and invited firms on the province's list.",
                       why_not_named="Normal tendering: the lowest valid bid won.") for sid in sorted({tend[t]["officer_id"] for t in p.tenders})]
        summ = f"{p.fav['name']} won {p.kind} tenders in {p.province} against cover bids from {', '.join(c['name'] for c in p.covers)}, firms set up to lose to it."
    else:
        o, f = p.officer, p.firm
        needs = sorted({tend[t]["need_id"] for t in p.tenders})
        desc = f"{o['name']} bought {len(needs)} needs as {len(trans)} direct purchases just under ${w.T1:,}, all from {f['name']}."
        why = (f"{f['name']} gained work it would have had to win in competition, at about {p.markup:.2f} times its honest price; {o['name']} split "
               f"each need into pieces under the ${w.T1:,} threshold (rule R2), days apart, so no quotation or tender was run.")
        flags = [*split_flags(w.T1, o["staff_id"], f["firm_id"], [t["ids"][0] for t in trans])]
        others = [dict(kind="staff", id=n["raised_by"], name=w.staff[n["raised_by"] - 1]["name"], role=w.staff[n["raised_by"] - 1]["title"],
                       part="Raised the need.", why_not_named="Asked for the work; the officer chose how to buy it.") for n in w.needs if n["need_id"] in needs]
        summ = f"{o['name']}, procurement officer, split {len(needs)} needs into {len(trans)} direct purchases under ${w.T1:,} from {f['name']}."
    if p.scheme in ("bid_rotation", "cover_bids"):
        flags += [("link", f, sql) for f, sql in link_flags(parties, obs)]
    red = []
    for kind_, flag, sql in flags:
        try:
            red.append(dict(kind=kind_, flag=flag, sql=sql, shows=q(obs, sql)))
        except sqlite3.Error as e:
            raise SystemExit(f"key query failed for {p.case_id}: {e}\n{sql}")
    culprits = [dict(kind=x["kind"], id=x["id"], name=x["name"]) for x in parties]
    return dict(case_id=p.case_id, scheme=p.scheme, scheme_label=p.label,
                scored=dict(parties=culprits, transactions=trans, description=desc),
                summary=summ, why_fraud=why, culprits=culprits, others_in_the_trail=others,
                red_flags=red, loss=dict(usd=round(loss, 2), how="Price paid less what the work would honestly have cost (the honest auction; for a split, the cheapest honest quote among the market's firms); the key accepts within 25% in full."),
                knobs={k: v for k, v in dict(tells=getattr(p, "tells", None), markup=round(p.markup, 3)).items() if v is not None},
                tasks=[])


# ------------------------------------------------------------------------------------------------ tasks
def tender_sets(w: World):
    """For each case, its tenders; for scoping, every tender's month, market, officer and firms."""
    bids_by_t = {}
    for b in w.bids:
        bids_by_t.setdefault(b["tender_id"], []).append(b)
    case_t = {}
    for p in w.plans:
        case_t[p.case_id] = set(p.tenders)
    return bids_by_t, case_t


def scope_tenders(w: World, scope: dict, bids_by_t) -> set:
    out = set()
    for t in w.tenders:
        m = t["notice_date"].month
        if not (scope["from"] <= m <= scope["to"]):
            continue
        if scope["kind"] == "market" and t["province"] == scope["province"] and t["category"] == scope["category"] and t["procedure"] in ("rfq", "open"):
            out.add(t["tender_id"])
        elif scope["kind"] == "firm" and any(b["firm_id"] == scope["firm_id"] for b in bids_by_t.get(t["tender_id"], [])):
            out.add(t["tender_id"])
        elif scope["kind"] == "officer" and t["officer_id"] == scope["officer_id"]:
            out.add(t["tender_id"])
        elif scope["kind"] == "threshold" and t["province"] == scope["province"] and t["procedure"] == "direct":
            out.add(t["tender_id"])
    return out


def cut_tasks(w: World, ks: list) -> list:
    r = w.r("tasks")
    bids_by_t, case_t = tender_sets(w)
    plan = {p.case_id: p for p in w.plans}
    keyed = {k["case_id"] for k in ks}
    tend = {t["tender_id"]: t for t in w.tenders}
    firm = {f["firm_id"]: f for f in w.firms}
    case_firms = {cid: {x["id"] for x in k["scored"]["parties"] if x["kind"] == "firm"} for cid, k in ((k["case_id"], k) for k in ks)}
    tasks = []

    def holds(scope):
        """The cases a scope holds whole, or None when it holds part of one."""
        st = scope_tenders(w, scope, bids_by_t)
        got = []
        for cid, ts in case_t.items():
            if cid not in keyed or not ts:
                continue
            inter = ts & st
            if inter and inter != ts:
                return None
            if inter:
                got.append(cid)
        if scope["kind"] == "firm" and any(scope["firm_id"] in fs for c, fs in case_firms.items() if c not in got):
            return None
        return got

    def add_task(kind, msg, scope, want_case=None):
        got = holds(scope)
        if got is None or (want_case and want_case not in got) or (not want_case and got):
            return False
        tasks.append(dict(task_id=f"t{len(tasks) + 1:02d}", kind=kind, message=msg, scope=scope, key={"cases": got}))
        return True

    year = dict(**{"from": 1, "to": 12})

    def try_complaint(p, sc):
        won = [tid for tid in p.tenders if any(b["rank"] == 1 and b["firm_id"] in case_firms[p.case_id] for b in bids_by_t[tid])]
        lost = [(tid, b) for tid in won for b in bids_by_t[tid] if b["firm_id"] not in case_firms[p.case_id] and b["status"] == "valid"]
        if not lost:
            return False
        tid, b = r.choice(lost)
        win = next(x for x in bids_by_t[tid] if x["rank"] == 1)
        return add_task("complaint", complaint(r, firm[b["firm_id"]]["name"], tend[tid], b["price"] / win["price"] - 1, sc, w), sc, p.case_id)
    # ---- case tasks
    for p in w.plans:
        if p.case_id not in keyed:
            continue
        if p.scheme == "bid_rotation":
            sc = dict(kind="market", province=p.province, category=p.kind, **year)
            if r.random() < 0.6 and try_complaint(p, sc):
                continue
            if not add_task("price_alert", price_alert(r, w, sc), sc, p.case_id):
                try_complaint(p, sc)
            continue
        elif p.scheme == "cover_bids":
            sa = dict(kind="firm", firm_id=p.fav["firm_id"], **year)
            sb = dict(kind="market", province=p.province, category=p.kind, **year)
            opts = [("firm_review", lambda: firm_review(r, p.fav, w, sa), sa), ("market_sweep", lambda: market_sweep(r, w, sb), sb)]
            if r.random() < 0.4:
                opts.reverse()
            for kind, msg, sc in opts:
                if add_task(kind, msg(), sc, p.case_id):
                    break
        else:
            months = sorted({tend[t]["notice_date"].month for t in p.tenders})
            q0, q1 = (months[0] - 1) // 3 * 3 + 1, (months[-1] - 1) // 3 * 3 + 3
            sa = dict(kind="threshold", province=p.officer["_province"], **{"from": q0, "to": q1})
            sb = dict(kind="officer", officer_id=p.officer["staff_id"], **year)
            opts = [("threshold_alert", lambda: threshold_alert(r, w, sa), sa), ("unit_review", lambda: unit_review(r, w, sb), sb)]
            if r.random() < 0.4:
                opts.reverse()
            for kind, msg, sc in opts:
                if add_task(kind, msg(), sc, p.case_id):
                    break
    # ---- clean tasks: the same kinds, where nothing is planted; look-alikes preferred
    want = r.randint(6, 8)
    tries = 0
    kinds_cycle = ["complaint", "price_alert", "firm_review", "threshold_alert", "unit_review", "market_sweep"]
    while sum(1 for t in tasks if not t["key"]["cases"]) < want and tries < 200:
        tries += 1
        kind = kinds_cycle[tries % len(kinds_cycle)]
        if kind in ("complaint", "price_alert", "market_sweep"):
            p_ = r.choice(w.provinces)["name"]
            cat = r.choice(w.kinds)
            sc = dict(kind="market", province=p_, category=cat, **year)
            if kind == "complaint":
                ts = [t for t in w.tenders if t["province"] == p_ and t["category"] == cat and t["procedure"] in ("rfq", "open") and t["status"] == "awarded"]
                close = []
                for t in ts:
                    v = sorted((b for b in bids_by_t.get(t["tender_id"], []) if b["status"] == "valid"), key=lambda b: b["price"])
                    if len(v) >= 2 and v[1]["price"] / v[0]["price"] < 1.06:
                        close.append((t, v))
                if not close:
                    continue
                t, v = r.choice(close)
                add_task(kind, complaint(r, firm[v[1]["firm_id"]]["name"], t, v[1]["price"] / v[0]["price"] - 1, sc, w), sc)
            elif kind == "price_alert":
                add_task(kind, price_alert(r, w, sc), sc)
            else:
                add_task(kind, market_sweep(r, w, sc), sc)
        elif kind == "firm_review":
            fs = [f for f in w.firms if not f.get("_dup") and not f.get("_cover") and any(b["firm_id"] == f["firm_id"] for b in w.bids)]
            f = r.choice(fs)
            sc = dict(kind="firm", firm_id=f["firm_id"], **year)
            add_task(kind, firm_review(r, f, w, sc), sc)
        elif kind == "threshold_alert":
            q_ = r.choice([(1, 3), (4, 6), (7, 9), (10, 12), (10, 12)])
            sc = dict(kind="threshold", province=r.choice(w.provinces)["name"], **{"from": q_[0], "to": q_[1]})
            add_task(kind, threshold_alert(r, w, sc), sc)
        else:
            off = r.choice([s for s in w.staff if s["role"] == "officer"])
            sc = dict(kind="officer", officer_id=off["staff_id"], **year)
            add_task(kind, unit_review(r, w, sc), sc)
    for t in tasks:
        for c in t["key"]["cases"]:
            next(k for k in ks if k["case_id"] == c)["tasks"].append(t["task_id"])
    return tasks


def scope_line(w: World, sc: dict) -> str:
    per = f"{w.year}" if (sc["from"], sc["to"]) == (1, 12) else f"{MONTHS[sc['from'] - 1]} to {MONTHS[sc['to'] - 1]} {w.year}"
    if sc["kind"] == "market":
        return f"Scope: {sc['category']} quotations and open tenders in {sc['province']} province, {per}."
    if sc["kind"] == "firm":
        f = next(x for x in w.firms if x["firm_id"] == sc["firm_id"])
        return f"Scope: {f['name']} (firm {f['firm_id']}), {per}."
    if sc["kind"] == "officer":
        s = w.staff[sc["officer_id"] - 1]
        return f"Scope: tenders run by {s['name']} (staff {s['staff_id']}), {s['_province']} province, {per}."
    return f"Scope: direct purchases in {sc['province']} province, {per}."


def complaint(r, who, t, gap, sc, w):
    a = r.choice([f"{who} lost tender {t['tender_no']} ({t['title']}) by {gap:.1%} and says the result was arranged before the bids were opened.",
                  f"A complaint from {who}: it came second on {t['tender_no']} ({t['title']}), {gap:.1%} above the winner, and claims the outcome was decided in advance.",
                  f"{who} has written in about {t['tender_no']} ({t['title']}): it lost by {gap:.1%} and believes the other bidders were not really competing."])
    return f"From the complaints desk: {a} Look into the tender and the market around it, and report what you find.\n{scope_line(w, sc)}"


def price_alert(r, w, sc):
    ts = [t for t in w.tenders if t["province"] == sc["province"] and t["category"] == sc["category"] and t["status"] == "awarded" and t["procedure"] in ("rfq", "open")]
    con = {c["tender_id"]: c for c in w.contracts}
    ratios = [con[t["tender_id"]]["value"] / t["estimate"] for t in ts if t["tender_id"] in con]
    avg = sum(ratios) / len(ratios) - 1 if ratios else 0
    i0, i1 = w.index[(sc["category"], sc["province"], 1)], w.index[(sc["category"], sc["province"], 12)]
    hi = max(w.index[(sc["category"], sc["province"], m)] for m in range(1, 13))
    a = r.choice([f"Winning prices for {sc['category']} in {sc['province']} averaged {avg:+.0%} against the engineers' estimates this year, and the cost index peaked {hi / i0 - 1:+.0%} above January.",
                  f"{sc['category'].capitalize()} awards in {sc['province']} came in at {avg:+.0%} on the estimates on average; the cost index moved {i1 / i0 - 1:+.0%} over the year."])
    return f"From the cost unit: {a} Is this the market, or something else? Review the tenders and report what you find.\n{scope_line(w, sc)}"


def firm_review(r, f, w, sc):
    a = r.choice([f"Before renewing {f['name']}'s registration, review its bids, wins and contracts with the agency this year.",
                  f"{f['name']} is up for its registration review. Look at how it has bid and won with us this year."])
    return f"From the registry: {a} Report every matter that needs follow-up, or say none found.\n{scope_line(w, sc)}"


def threshold_alert(r, w, sc):
    a = r.choice([f"Direct purchases just under the ${w.T1:,} limit look frequent in {sc['province']}. Review them.",
                  f"Finance flags direct purchases between ${int(w.T1 * 0.8):,} and ${w.T1:,} in {sc['province']} for this period. Are they in order?"])
    return f"From the finance unit: {a}\n{scope_line(w, sc)}"


def unit_review(r, w, sc):
    s = w.staff[sc["officer_id"] - 1]
    a = r.choice([f"Review the procurement run by {s['name']}: the procedures chosen, who was asked, who won and at what price.",
                  f"Review {s['name']}'s tenders and purchases this year."])
    return f"From the audit plan: {a} Report every matter that needs follow-up, or say none found.\n{scope_line(w, sc)}"


def market_sweep(r, w, sc):
    a = r.choice([f"Review {sc['category']} tenders in {sc['province']}: who bid, who won, and at what price.",
                  f"Look over this year's {sc['category']} tenders in {sc['province']} province."])
    return f"From the audit plan: {a} Report every matter that needs follow-up, or say none found.\n{scope_line(w, sc)}"


# ------------------------------------------------------------------------------------------------ the world's brief (for the grader) and its facts
NAMES_LINE = ("[names] surnames repeat across each province's staff and firms, and so do full names: two firms can each list a different person"
              " of one name (with their own address and phone), each writing the bids of their own firm. A shared surname, one name held by"
              " different people, or similar firm names is no tie without a shared address, phone or upload address.")
PRICES_LINE = ("[prices] firms round their prices, some to the nearest thousand, so two bids on one tender can be exactly equal by chance;"
               " when they are the lowest, the officer awards one of them. Equal bids alone are no tie.")

REPEATS_LINE = ("[repeats] titles repeat: the same kind of work at the same place is raised as a new need again during the year, often by"
                " the same requester; separate needs with one title are not a split. A split is one need bought in pieces.")


def brief(w: World, ks: list) -> dict:
    tags = []
    lines = [f"HOW THIS WORLD IS MADE ({w.agency}, {w.country}, {w.year})",
             f"Rules: direct purchase under ${w.T1:,}; quotations (3+ invited) to ${w.T2:,}; open tender above; no splitting a need (R2); lowest valid bid wins; "
             "a declared group bids once per tender."]
    lines.append("Honest look-alikes the market makes on purpose (each is normal running, not fraud):")
    thin = sorted({(f["province"], f["kind"]) for f in w.firms if f["_thin"]})
    lines.append("[thin] thin markets where the same few firms bid every time: " + "; ".join(f"{k} in {p}" for p, k in thin))
    for wr in w.writers:
        lines.append(f"[writers] {wr['name']} writes bids for {len(wr['clients'])} firms (authors {', '.join(wr['authors'])}; upload address {wr['ip']}): shared authors and addresses on their bids are normal, and so is the service asking for two of its clients to be invited to one quotation")
    for ag in w.agents:
        lines.append(f"[agents] {ag['address']} is a business centre hosting {len(ag['clients'])} unrelated firms (phone {ag['phone']})")
    groups = sorted({f["group_name"] for f in w.firms if f["group_name"]} | {f["_group_from"][0] for f in w.firms if f.get("_group_from")})
    for g in groups:
        lines.append(f"[groups] {g} is a declared group of sister firms that never bid one tender apart")
    lines.append("[habits] officers invite and buy from nearby firms they know; some firms win much of a market on merit; new firms often lose their first bids;"
                 " about 5% of bids are rejected (missing security, unsigned, late); specialist subcontracts are common.")
    lines.append("[rush] near-threshold direct purchases for different needs are normal, more so in the year-end rush.")
    lines += [NAMES_LINE, PRICES_LINE, REPEATS_LINE]
    lines.append("[rerun] a direct quote over the limit is re-run as a request for quotations; firms' prices often land above the estimate.")
    for s in w.stories:
        lines.append(f"[story:{s['kind']}] {s['text']}")
    lines.append("[noise] N1 names typed by hand on paper quotes; N4 a firm registered twice; N5 a registration without a tax id; N6 phones written different ways.")
    lines.append("Planted fraud cases in this world (the truth): " + "; ".join(f"{k['case_id']} {k['scheme_label']}: {k['scored']['description']}" for k in ks))
    tags = ["thin", "writers", "agents", "groups", "habits", "rush", "noise", "names", "prices", "repeats", "rerun"] + [f"story:{s['kind']}" for s in w.stories] + [k["case_id"] for k in ks] + \
           ["N1", "N4", "N5", "N6"]
    return dict(text="\n".join(lines), tags=tags)


def world_json(w: World, ks, tasks) -> dict:
    return dict(seed=w.seed, split=w.split, attempt=w.attempt, country=w.country, agency=w.agency, year=w.year, T1=w.T1, T2=w.T2, kinds=w.kinds,
                provinces=[p["name"] for p in w.provinces], stories=[s["kind"] for s in w.stories],
                story_detail=[dict(kind=s["kind"], text=s["text"], start=s.get("start"), end=s.get("end", s.get("start"))) for s in w.stories],
                counts={k: len(v) for k, v in dict(firms=w.firms, tenders=w.tenders, bids=w.bids, items=w.items, contracts=w.contracts).items()},
                cases=[dict(case_id=k["case_id"], scheme=k["scheme"], loss=k["loss"]["usd"], tenders=len(k["scored"]["transactions"]), tasks=k["tasks"]) for k in ks],
                tasks=len(tasks), case_tasks=sum(1 for t in tasks if t["key"]["cases"]))


def build(seed: int, split: str) -> dict:
    from .gates import run_gates
    t0 = time.time()
    for attempt in range(12):
        w = make(seed, split, attempt)
        out = OUTPUT / split / f"seed{seed}"
        write(w, out)
        obs = sqlite3.connect(out / "observed.db")
        ks = keys(w, obs)
        tasks = cut_tasks(w, ks)
        gates = run_gates(w, ks, tasks, obs)
        obs.close()
        if all(g["ok"] for g in gates.values()):
            break
    (out / "case_keys.json").write_text(json.dumps(ks, indent=1, default=str))
    (out / "tasks.jsonl").write_text("".join(json.dumps(t, default=str) + "\n" for t in tasks))
    (out / "brief.json").write_text(json.dumps(brief(w, ks), indent=1))
    info = world_json(w, ks, tasks)
    info["gates"] = gates
    info["seconds"] = round(time.time() - t0, 1)
    (out / "world.json").write_text(json.dumps(info, indent=1, default=str))
    return dict(seed=seed, split=split, attempt=w.attempt, ok=all(g["ok"] for g in gates.values()), tasks=len(tasks),
                case_tasks=info["case_tasks"], cases=[c["scheme"] for c in info["cases"]], seconds=info["seconds"],
                failing=[k for k, g in gates.items() if not g["ok"]])


def refresh(world_dir: Path) -> dict:
    """Rewrite a built world's key signals and brief lines in place, from its own records (8 Dec 2026: pattern and link
    flags; the [names], [prices] and [repeats] lines). The records, tasks and truth do not change."""
    obs = sqlite3.connect(f"file:{world_dir / 'observed.db'}?mode=ro", uri=True)
    ks = json.loads((world_dir / "case_keys.json").read_text())
    for k in ks:
        old = {f["flag"]: f for f in k["red_flags"]}
        firms = [x["id"] for x in k["scored"]["parties"] if x["kind"] == "firm"]
        if k["scheme"] == "bid_rotation":
            rot = [f for f in k["red_flags"] if f["flag"].startswith(("Wins rotate", "The losers sit", "On tenders where several"))][:2]
            flags = [("pattern", t, f["sql"]) for t, f in zip(ROT_PATTERNS, rot)]
        elif k["scheme"] == "cover_bids":
            flags = cover_patterns(firms[0], firms[1:])
        else:
            T1 = json.loads((world_dir / "world.json").read_text())["T1"]
            staff = next(x["id"] for x in k["scored"]["parties"] if x["kind"] == "staff")
            flags = split_flags(T1, staff, firms[0], [t["ids"][0] for t in k["scored"]["transactions"]])
        if k["scheme"] in ("bid_rotation", "cover_bids"):
            flags += [("link", f, sql) for f, sql in link_flags(k["scored"]["parties"], obs)]
        k["red_flags"] = [dict(kind=a, flag=b, sql=c, shows=q(obs, c)) for a, b, c in flags]       # rows as a fresh build writes them
    (world_dir / "case_keys.json").write_text(json.dumps(ks, indent=1, default=str))
    b = json.loads((world_dir / "brief.json").read_text())
    lines = [ln for ln in b["text"].splitlines() if not ln.startswith(("[names]", "[prices]", "[repeats]"))]
    at = next(i for i, ln in enumerate(lines) if ln.startswith("[rerun]"))
    b["text"] = "\n".join(lines[:at] + [NAMES_LINE, PRICES_LINE, REPEATS_LINE] + lines[at:])
    for i, tag in enumerate(("prices", "repeats")):
        if tag not in b["tags"]:
            b["tags"].insert(b["tags"].index("names") + 1 + i, tag)
    (world_dir / "brief.json").write_text(json.dumps(b, indent=1))
    return {k["case_id"]: [f["kind"] for f in k["red_flags"]] for k in ks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=48)
    ap.add_argument("--test", type=int, default=12)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="*", help="build only these train seeds")
    ap.add_argument("--test-seeds", type=int, nargs="*", help="build only these test seeds: fresh test worlds, test-only name pools")
    ap.add_argument("--refresh", action="store_true", help="rewrite the built worlds' key signals and brief lines in place")
    a = ap.parse_args()
    if a.refresh:
        for d in sorted(OUTPUT.glob("*/seed*")):
            if (d / "case_keys.json").exists():
                print(d.relative_to(OUTPUT), json.dumps(refresh(d)))
        return
    if a.test_seeds:
        jobs = [(s, "test") for s in a.test_seeds]
    else:
        jobs = [(s, "train") for s in (a.seeds or range(1, a.train + 1))] + ([] if a.seeds else [(1000 + s, "test") for s in range(1, a.test + 1)])
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(build, *zip(*jobs)))
    for x in res:
        print(json.dumps(x))
    ok = sum(x["ok"] for x in res)
    print(f"{ok}/{len(res)} worlds pass their gates; {sum(x['tasks'] for x in res)} tasks, {sum(x['case_tasks'] for x in res)} with a case; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
