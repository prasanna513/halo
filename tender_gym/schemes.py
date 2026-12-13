"""The three schemes, as plans the year runs. A plan is cast from the base world (before any bid), marks the tenders it
works on, and changes decisions there only: who bids, at what price, from where, and who gets a subcontract. Every
knob (ring size, markup, cover band, which tells it leaves) is drawn per case, so no two worlds' cases look alike.

  C1 bid_rotation      3-4 firms in one market take turns winning; covers bid a band above the turn's winner
  C2 cover_bids        a favourite wins with one or two firms set up to lose to it
  I3 split_purchase    an officer buys one need as several direct purchases just under the threshold, from one firm
"""
from __future__ import annotations

import datetime as dt
import math

from .world import World, add, bid_meta, honest_price, new_firm, restyle, wday

GENERAL = {"road works": ["milling and haulage", "surfacing labour", "earthworks"], "building works": ["general building labour", "blockwork", "groundworks"],
           "water works": ["trench excavation", "pipe laying labour"], "facilities services": ["cleaning staff"], "electrical works": ["installation labour"]}


class Plan:
    scheme = ""
    label = ""

    def __init__(self, case_id: str, w: World):
        self.case_id = case_id
        self.r = w.r("plan", case_id)
        self.tenders = []          # tender ids it worked on
        self.ok = False

    def on_bids(self, w, t, bids, fs):
        return bids

    def on_award(self, w, t, win, cid):
        pass

    def planted(self, w, b):
        b["_planted"] = self.case_id
        return b


def market_counts(w: World):
    out = {}
    for t in w.tenders:
        if t["procedure"] in ("rfq", "open") and not t["_plan"]:
            out.setdefault((t["province"], t["category"]), []).append(t)
    return out


def free_firms(w: World, province: str, kind: str, used: set) -> list:
    return [f for f in w.firms if f["province"] == province and f["kind"] == kind and not f["group_name"] and not f.get("_group_from")
            and not f.get("_debarred") and not f.get("_enters") and f["firm_id"] not in used and not f.get("_new")]


# ------------------------------------------------------------------------------------------------ C1
class Rotation(Plan):
    scheme, label = "bid_rotation", "Bid rotation"

    def cast(self, w: World, used: set) -> bool:
        r = self.r
        mk = market_counts(w)
        opens = lambda ts: sum(1 for t in ts if t["procedure"] == "open")
        cands = [(k, ts) for k, ts in mk.items() if len(free_firms(w, *k, used)) >= 6 and opens(ts) >= 10]
        if not cands:
            return False
        cands = sorted(cands, key=lambda x: -opens(x[1]))[:3]          # rings form where there is open work to share
        (self.province, self.kind), ts = r.choice(sorted(cands, key=lambda x: x[0]))
        pool = sorted(free_firms(w, self.province, self.kind, used), key=lambda f: f["_eff"] / (1 + f["_cap"] / 1e6))
        self.ring = r.sample(pool[:5], r.choice([3, 3, 4]))      # the market's strongest firms: together they can carry it
        self.start, self.end = r.randint(1, 4), r.randint(9, 12)
        self.markup = r.uniform(1.12, 1.25)
        self.band = (r.uniform(0.015, 0.035), r.uniform(0.05, 0.09))
        self.tells = r.sample(["one_author", "one_ip", "shared_address", "relatives", "subcontracts"], r.choice([2, 3, 3]))
        self.leader = self.ring[0]
        self.turn = r.randint(0, len(self.ring) - 1)
        for t in ts:
            if self.start <= t["notice_date"].month <= self.end:
                t["_plan"] = self
        if "shared_address" in self.tells:                        # a member registered at the leader's yard
            f = self.ring[-1]
            f["address"] = self.leader["address"].replace("Unit", "Yard")
            self.shared_address = (self.leader["firm_id"], f["firm_id"])
        if "relatives" in self.tells:                             # a member's director is the leader's owner's relative
            f = self.ring[1]
            own = next(p for p in w.people if p["firm_id"] == self.leader["firm_id"] and p["role"] == "owner")
            di = next(p for p in w.people if p["firm_id"] == f["firm_id"] and p["role"] == "director")
            di["name"] = f"{r.choice(w._first)} {own['name'].split()[-1]}"
            di["address"] = own["address"].replace(" Road", " Rd")
            di["phone"] = restyle(r, own["phone"])
            self.relatives = (own["person_id"], di["person_id"])
        used |= {f["firm_id"] for f in self.ring}
        return True

    def on_bids(self, w, t, bids, fs):
        ring_ids = [f["firm_id"] for f in self.ring]
        if t["procedure"] == "open":
            members = [f for f in self.ring if f in fs]
        else:
            members = [f for f in self.ring if f in t["_invited"]]
        if len(members) < 2:
            return bids
        r = w.r("ring", self.case_id, t["tender_id"])
        honest = {b["firm"]["firm_id"]: b for b in bids}
        winner = members[self.turn % len(members)]
        self.turn += 1
        out = [b for b in bids if b["firm"]["firm_id"] not in ring_ids]
        hp = honest[winner["firm_id"]]["price"] if winner["firm_id"] in honest else honest_price(w, t, winner)
        rivals = [b["price"] for b in out if b["status"] == "valid"]
        wprice = hp * self.markup
        if rivals:                                    # a ring prices just under the outsiders it expects, never below its own cost
            wprice = max(hp, min(wprice, min(rivals) * r.uniform(0.97, 0.995)))
        wprice = round(wprice, -1)
        wmeta = bid_meta(w, t, winner, w.r("bid", t["_key"], winner["firm_id"]))
        out.append(self.planted(w, dict(firm=winner, price=wprice, status="valid", reject_reason=None, **wmeta)))
        for f in members:
            if f is winner:
                continue
            meta = bid_meta(w, t, f, w.r("bid", t["_key"], f["firm_id"]))
            if "one_author" in self.tells and r.random() < 0.8:
                meta["file_author"] = self.leader["_estimator"]
            if "one_ip" in self.tells and r.random() < 0.8:
                meta["upload_ip"] = self.leader["_ip"]
                meta["submitted_at"] = wmeta["submitted_at"] + dt.timedelta(minutes=r.randint(2, 35))
            out.append(self.planted(w, dict(firm=f, price=round(wprice * (1 + r.uniform(*self.band)), -1), status="valid", reject_reason=None, **meta)))
        self.tenders.append(t["tender_id"])
        return out

    def on_award(self, w, t, win, cid):
        if t["tender_id"] not in self.tenders or win["firm"] not in self.ring:
            return
        r = w.r("ringsub", self.case_id, t["tender_id"])
        if "subcontracts" in self.tells and r.random() < 0.6:
            losers = [f for f in self.ring if f is not win["firm"]]
            sub = r.choice(losers)
            w.subcontracts.append(dict(subcontract_id=len(w.subcontracts) + 1, contract_id=cid, firm_id=sub["firm_id"],
                                       share_pct=round(r.uniform(12, 22), 1), scope=r.choice(GENERAL[t["category"]]),
                                       approved_on=add(dt.date.fromisoformat(w.contracts[-1]["signed_on"]), r.randint(5, 40)).isoformat()))
            w.case_rows.append(dict(case_id=self.case_id, table_name="subcontracts", row_id=len(w.subcontracts), role="created"))


# ------------------------------------------------------------------------------------------------ C2
class Cover(Plan):
    scheme, label = "cover_bids", "Cover bids from firms set up to lose"

    def cast(self, w: World, used: set) -> bool:
        r = self.r
        mk = market_counts(w)
        cands = [(k, ts) for k, ts in mk.items() if len(free_firms(w, *k, used)) >= 4 and len(ts) >= 10]
        if not cands:
            return False
        (self.province, self.kind), ts = r.choice(sorted(cands, key=lambda x: x[0]))
        pool = sorted([f for f in free_firms(w, self.province, self.kind, used) if f["size_class"] in ("small", "medium", "large")], key=lambda f: f["_eff"])
        if not pool:
            return False
        self.fav = r.choice(pool[:3])                 # an efficient firm, that wins on merit too
        self.start, self.end = r.randint(1, 3), r.randint(10, 12)
        self.markup = r.uniform(1.12, 1.22)
        self.tells = r.sample(["director_at_owner_home", "contact_phone", "shared_surname", "one_ip"], r.choice([2, 2, 3]))
        if not set(self.tells) & {"director_at_owner_home", "contact_phone", "one_ip"}:     # at least one hard tie to the favourite
            self.tells.append(r.choice(["director_at_owner_home", "contact_phone", "one_ip"]))
        own = next(p for p in w.people if p["firm_id"] == self.fav["firm_id"] and p["role"] == "owner")
        self.covers = []
        for i in range(r.choice([1, 2, 2])):
            reg = dt.date(w.year, 1, 1) + dt.timedelta(days=r.randint(-60, (self.start - 1) * 30))
            f = new_firm(w, r, self.province, self.kind, self.fav["district_id"], reg)
            f["_cover"] = True
            ppl = [p for p in w.people if p["firm_id"] == f["firm_id"]]
            di = next(p for p in ppl if p["role"] == "director")
            ct = next(p for p in ppl if p["role"] == "contact")
            if "director_at_owner_home" in self.tells:
                di["address"] = own["address"].replace("Road", "Rd.")
            if "shared_surname" in self.tells:
                di["name"] = f"{r.choice(w._first)} {own['name'].split()[-1]}"
            if "contact_phone" in self.tells:
                ct["phone"] = restyle(r, self.fav["phone"])
            self.covers.append(f)
        for t in ts:
            if self.start <= t["notice_date"].month <= self.end and t["notice_date"].isoformat() > max(c["registered_on"] for c in self.covers):
                t["_plan"] = self
        used |= {self.fav["firm_id"]} | {c["firm_id"] for c in self.covers}
        return True

    def on_bids(self, w, t, bids, fs):
        if self.fav not in fs:
            return bids
        r = w.r("cover", self.case_id, t["tender_id"])
        ids = [self.fav["firm_id"]] + [c["firm_id"] for c in self.covers]
        others = [b for b in bids if b["firm"]["firm_id"] not in ids]
        if t["procedure"] == "rfq":            # the favourite and its covers ask to be on the list and take its places: the officer fills the rest
            k = max(3, len(t["_invited"]))
            real = [f for f in t["_invited"] if f["firm_id"] not in ids][:max(0, k - 1 - len(self.covers))]
            t["_invited"] = [self.fav] + self.covers + real
            ra = w.r("cover_ask", self.case_id, t["tender_id"])          # how often they ask is the case's own: not every time
            ask_c = w.r("cover_rate", self.case_id).uniform(0.35, 0.85)
            ask_f = w.r("fav_rate", self.case_id).uniform(0.15, 0.6)
            t["_asked"] = (t.get("_asked", set()) & {f["firm_id"] for f in real}) | {c["firm_id"] for c in self.covers if ra.random() < ask_c} \
                | ({self.fav["firm_id"]} if ra.random() < ask_f else set())
            keep = {f["firm_id"] for f in real}
            others = [b for b in others if b["firm"]["firm_id"] in keep]
        honest = {b["firm"]["firm_id"]: b for b in bids}
        hp = honest[self.fav["firm_id"]]["price"] if self.fav["firm_id"] in honest else honest_price(w, t, self.fav)
        real = [b["price"] for b in others if b["status"] == "valid"]
        price = hp * self.markup
        if real:                                       # against real rivals it prices just under them, never below its cost
            price = max(hp, min(price, min(real) * r.uniform(0.97, 0.995)))
        price = round(price, -1)
        fmeta = bid_meta(w, t, self.fav, w.r("bid", t["_key"], self.fav["firm_id"]))
        out = others + [self.planted(w, dict(firm=self.fav, price=price, status="valid", reject_reason=None, **fmeta))]
        for c in self.covers:
            meta = bid_meta(w, t, c, w.r("bid", t["_key"], c["firm_id"]))
            if "one_ip" in self.tells and r.random() < 0.8:
                meta["upload_ip"] = self.fav["_ip"]
                meta["submitted_at"] = fmeta["submitted_at"] + dt.timedelta(minutes=r.randint(1, 20))
            st, why = ("rejected", "no bid security") if t["procedure"] == "open" and r.random() < 0.25 else ("valid", None)
            out.append(self.planted(w, dict(firm=c, price=round(price * (1 + r.uniform(0.05, 0.15)), -1), status=st, reject_reason=why, **meta)))
        self.tenders.append(t["tender_id"])
        return out


# ------------------------------------------------------------------------------------------------ I3
class Split(Plan):
    scheme, label = "split_purchase", "Split purchases under the threshold"

    def cast(self, w: World, used: set) -> bool:
        r = self.r
        kinds = [k for k in w.kinds if k in ("facilities services", "electrical works", "building works")]
        offs = [s for s in w.staff if s["role"] == "officer" and s["staff_id"] not in used]
        r.shuffle(offs)
        for off in offs:
            for kind in r.sample(kinds, len(kinds)):
                needs = [n for n in w.needs if n["unit_id"] in off["_districts"] and n["category"] == kind and 1.6 * w.T1 <= n["estimate"] <= 4.5 * w.T1
                         and not n["_tag"] and 2 <= int(n["raised_on"][5:7]) <= 11]
                fs = [f for f in free_firms(w, off["_province"], kind, used)]
                if len(needs) >= 2 and fs:
                    self.officer, self.kind = off, kind
                    self.firm = r.choice(fs)
                    self.needs = r.sample(needs, min(len(needs), r.choice([2, 2, 3])))
                    self.markup = r.uniform(1.12, 1.25)
                    self.style = r.choice(["part", "phase", "same", "site"])
                    self.restructure(w)
                    used |= {self.firm["firm_id"], off["staff_id"]}
                    return True
        return False

    def restructure(self, w: World):
        r = self.r
        keep = []
        for t in w.tenders:
            if t["need_id"] in {n["need_id"] for n in self.needs}:
                continue
            keep.append(t)
        w.tenders[:] = keep
        self.pieces = []
        for n in self.needs:
            k = max(2, math.ceil(n["estimate"] * self.markup / (w.T1 * r.uniform(0.9, 0.99))))     # pieces the firm can mark up and stay under the limit
            day = wday(add(dt.date.fromisoformat(n["raised_on"]), r.randint(3, 8)))
            for i in range(k):
                title = {"part": f"{n['title']} (part {i + 1})", "phase": f"{n['title']} - phase {i + 1}", "same": n["title"],
                         "site": f"{n['title']}, area {chr(65 + i)}"}[self.style]
                t = dict(need_id=n["need_id"], unit_id=n["unit_id"], province=self.officer["_province"], officer_id=self.officer["staff_id"],
                         procedure="direct", category=n["category"], title=title, notice_date=day,
                         deadline_at=dt.datetime.combine(wday(add(day, 7)), dt.time(12, 0)), estimate=round(n["estimate"] / k * r.uniform(0.95, 1.04), -2),
                         status="open", emergency_ref=None, _key=f"n{n['need_id']}p{i}", _plan=self, _est_month=int(n["raised_on"][5:7]))
                t["estimate"] = min(t["estimate"], w.T1 - 100)
                w.tenders.append(t)
                self.pieces.append(t)
                day = wday(add(day, r.randint(1, 3)))

    def on_bids(self, w, t, bids, fs):
        hp = honest_price(w, t, self.firm)
        price = min(round(hp * self.markup, -1), w.T1 - 10)
        if price < t["estimate"] * 0.9:
            price = round(min(w.T1 - 10, t["estimate"] * self.markup), -1)
        meta = bid_meta(w, t, self.firm, w.r("bid", t["_key"], self.firm["firm_id"]))
        self.tenders.append(t["tender_id"])
        fair = min([honest_price(w, t, f) for f in fs] + [hp])           # what a quotation among the market's firms would honestly have cost
        self.fair_total = getattr(self, "fair_total", 0.0) + fair
        return [self.planted(w, dict(firm=self.firm, price=price, status="valid", reject_reason=None, **meta))]


SCHEMES = {"rotation": Rotation, "cover": Cover, "split": Split}
