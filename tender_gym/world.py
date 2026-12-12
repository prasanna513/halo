"""One world from a seed: a public works agency, its market of firms and a year of tenders, with the honest quirks of a
real market. Every random decision draws from a stream keyed by what it decides (a tender, a firm, a bid), so a plan
that changes one decision moves nothing else: the honest bid behind every planted one is kept in the truth.

Schemes (schemes.py) hook into the bidding through Plan objects; the author (author.py) casts them, then cuts tasks.
"""
from __future__ import annotations

import datetime as dt
import math
import random
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from .names import (AGENCY_FORMS, COUNTRIES, FIRST, KIND_FORMS, PLACE_PRE, PLACE_SUF, STEM_SUF, STREETS, SURNAMES,
                    WRITER_FORMS, half)

ITEMS = {   # kind: [(code, description, uom, base rate, share of a job)]
    "road works": [("RW-110", "Mill existing surface 40 mm", "m2", 6.5, 0.18), ("RW-210", "Asphalt base course AC-20, 60 mm", "m2", 21.0, 0.3),
                   ("RW-305", "Asphalt wearing course AC-14, 40 mm", "m2", 16.5, 0.25), ("RW-410", "Thermoplastic road marking", "m", 4.2, 0.07),
                   ("RW-520", "Kerb renewal, precast", "m", 38.0, 0.1), ("RW-610", "Traffic management, lane closure", "day", 950.0, 0.1)],
    "building works": [("BW-101", "Strip out and disposal", "m2", 24.0, 0.12), ("BW-220", "Blockwork walls 140 mm", "m2", 68.0, 0.22),
                       ("BW-330", "Roof covering, profiled sheet", "m2", 52.0, 0.2), ("BW-440", "Windows, aluminium double glazed", "each", 690.0, 0.16),
                       ("BW-550", "Internal finishes and paint", "m2", 19.0, 0.15), ("BW-660", "Site set-up and welfare", "week", 1400.0, 0.15)],
    "water works": [("WW-120", "Ductile iron main DN150, laid", "m", 210.0, 0.35), ("WW-230", "Valve chamber complete", "each", 4800.0, 0.15),
                    ("WW-340", "Excavation in trench", "m3", 34.0, 0.18), ("WW-450", "Pump set 15 kW, installed", "each", 18500.0, 0.17),
                    ("WW-560", "Reinstatement of surfaces", "m2", 29.0, 0.15)],
    "facilities services": [("FS-100", "Cleaning, office areas", "month", 2100.0, 0.35), ("FS-210", "Grounds maintenance visit", "visit", 380.0, 0.2),
                            ("FS-320", "Security guarding", "hour", 21.0, 0.25), ("FS-430", "Pest control visit", "visit", 160.0, 0.1),
                            ("FS-540", "Waste collection", "lift", 45.0, 0.1)],
    "electrical works": [("EW-110", "Rewire, per circuit", "each", 420.0, 0.3), ("EW-220", "LED luminaire supply and fit", "each", 310.0, 0.25),
                         ("EW-330", "Distribution board replacement", "each", 2600.0, 0.15), ("EW-440", "Street lighting column", "each", 1900.0, 0.2),
                         ("EW-550", "Testing and certification", "day", 640.0, 0.1)]}
MEDIAN = {"road works": 160000, "building works": 190000, "water works": 260000, "facilities services": 26000, "electrical works": 42000}
NEEDS_PER_DISTRICT = {"road works": 7, "building works": 6, "water works": 4, "facilities services": 9, "electrical works": 7}
WORKS = {"road works", "building works", "water works"}
SPECIALIST = {"road works": ["road markings", "traffic signals", "materials testing"],
              "building works": ["electrical installation", "plumbing", "lift installation"],
              "water works": ["pump commissioning", "pipe inspection by camera", "telemetry"],
              "facilities services": ["window cleaning at height"], "electrical works": ["access platform hire"]}
FACILITIES = ["District Hospital", "Central Library", "Primary School", "Court House", "Police Station", "Health Clinic", "Records Office", "Sports Hall"]
TITLES = {
    "road works": ["Resurface {road} km {a}-{b}", "Patch and seal {road} near {place}", "Road markings renewal, {district}", "Drainage repair on {road}"],
    "building works": ["Roof repair at {district} {facility}", "Refurbish classroom block, {district}", "Extension to {district} {facility}", "Window replacement at {facility}, {district}"],
    "water works": ["Replace water main on {street} Road, {district}", "Pump station overhaul, {district}", "Sewer relining, {district}", "Valve renewal at {district} reservoir"],
    "facilities services": ["Cleaning of {district} {facility}", "Grounds maintenance, {district}", "Security guarding at {district} {facility}", "Pest control, {district} offices"],
    "electrical works": ["Rewire {district} {facility}", "Street lighting upgrade, {road}", "Emergency lighting repair, {district} {facility}", "Lighting upgrade at {district} {facility}"]}
REJECT = ["no bid security", "bid security expired", "form of tender not signed", "late submission"]
BANKS = ["First Provincial Bank", "Union Trust", "Merchant Savings", "Cooperative Bank", "Harbour Bank"]


def R(world_key: str, *key) -> random.Random:
    return random.Random(":".join(map(str, (world_key,) + key)))


def add(d: dt.date, n: int) -> dt.date:
    return d + dt.timedelta(days=n)


def wday(d: dt.date) -> dt.date:
    while d.weekday() >= 5:
        d = add(d, 1)
    return d


@dataclass
class World:
    seed: int
    split: str
    attempt: int = 0
    key: str = ""
    year: int = 0
    country: str = ""
    agency: str = ""
    T1: int = 0
    T2: int = 0
    kinds: list = field(default_factory=list)
    units: list = field(default_factory=list)
    staff: list = field(default_factory=list)
    firms: list = field(default_factory=list)
    people: list = field(default_factory=list)
    writers: list = field(default_factory=list)
    agents: list = field(default_factory=list)
    rates: list = field(default_factory=list)
    index: dict = field(default_factory=dict)
    stories: list = field(default_factory=list)
    needs: list = field(default_factory=list)
    tenders: list = field(default_factory=list)
    invitations: list = field(default_factory=list)
    bids: list = field(default_factory=list)
    items: list = field(default_factory=list)
    contracts: list = field(default_factory=list)
    subcontracts: list = field(default_factory=list)
    honest: list = field(default_factory=list)       # truth: every bid as it would honestly have been
    events: list = field(default_factory=list)       # truth: honest look-alikes and noise, with the rows they explain
    case_rows: list = field(default_factory=list)    # truth: rows a plan wrote or changed
    plans: list = field(default_factory=list)

    def r(self, *key) -> random.Random:
        return R(self.key, *key)

    def event(self, kind: str, table: str, row_id, reason: str):
        self.events.append(dict(kind=kind, table_name=table, row_id=row_id, reason=reason))

    @property
    def provinces(self):
        return [u for u in self.units if u["kind"] == "province"]

    @property
    def districts(self):
        return [u for u in self.units if u["kind"] == "district"]

    def unit(self, uid):
        return self.units[uid - 1]

    def km(self, a, b) -> float:
        ua, ub = self.unit(a), self.unit(b)
        return math.hypot(ua["x_km"] - ub["x_km"], ua["y_km"] - ub["y_km"])

    def idx(self, kind: str, province: str, d: dt.date) -> float:
        return self.index[(kind, province, d.month)]


# ------------------------------------------------------------------------------------------------ the agency
def profile(w: World):
    r = w.r("profile")
    w.country = r.choice(half(COUNTRIES, w.split))
    w.agency = r.choice(AGENCY_FORMS).format(c=w.country)
    w.year = r.randint(2023, 2027)
    w.T1 = r.choice([20000, 25000, 30000])
    w.T2 = r.choice([150000, 200000, 250000])
    pool = list(KIND_FORMS)
    w.kinds = sorted(r.sample(pool, r.choice([3, 4])))
    if not set(w.kinds) & {"facilities services", "electrical works", "building works"}:
        w.kinds[0] = "facilities services"
    places = [p + s for p in half(PLACE_PRE, w.split) for s in PLACE_SUF]
    r.shuffle(places)
    n_prov = r.randint(6, 9)
    w.units.append(dict(unit_id=1, kind="hq", name=f"{w.agency} headquarters", parent_id=None, province=None, x_km=300.0, y_km=220.0))
    provs = []
    for i in range(n_prov):
        name = places.pop()
        x, y = 90 + 190 * (i % 3) + r.uniform(-30, 30), 70 + 160 * (i // 3) + r.uniform(-25, 25)
        u = dict(unit_id=len(w.units) + 1, kind="province", name=name, parent_id=1, province=name, x_km=round(x, 1), y_km=round(y, 1))
        w.units.append(u)
        provs.append(u)
    w.units[0]["province"] = provs[0]["name"]
    for p in provs:
        for _ in range(r.randint(2, 4)):
            w.units.append(dict(unit_id=len(w.units) + 1, kind="district", name=places.pop(), parent_id=p["unit_id"], province=p["name"],
                                x_km=round(p["x_km"] + r.uniform(-50, 50), 1), y_km=round(p["y_km"] + r.uniform(-45, 45), 1)))


def phone(r: random.Random, area: int) -> str:
    return f"0{area} {r.randint(200, 989)} {r.randint(1000, 9999)}"


def restyle(r: random.Random, ph: str) -> str:
    """The same number written another way (noise N6)."""
    d = ph.replace(" ", "")
    return r.choice([d, f"({d[:3]}) {d[3:6]}-{d[6:]}", f"+{w_cc(d)} {d[1:4]} {d[4:]}", ph.replace(" ", "-")])


def w_cc(d: str) -> str:
    return "44" if d[1] in "12" else "47"


def people_pools(w: World):
    r = w.r("pools")
    sur = half(SURNAMES, w.split)
    first = half(FIRST, w.split)
    w._sur = {p["name"]: r.sample(sur, min(30, len(sur))) for p in w.provinces}
    w._addresses = set()
    w._first = first
    w._area = {p["name"]: 20 + i * 7 for i, p in enumerate(w.provinces)}


def person(w: World, r: random.Random, province: str, surname: str | None = None) -> str:
    return f"{r.choice(w._first)} {surname or r.choice(w._sur[province])}"


def home(w: World, r: random.Random, district: dict) -> str:
    """A home address no one else has: shared addresses happen only on purpose (a scheme's ties, a business centre)."""
    while True:
        a = f"{r.randint(2, 240)} {r.choice(STREETS)} Road, {district['name']}"
        if a not in w._addresses:
            w._addresses.add(a)
            return a


def build_staff(w: World):
    r = w.r("staff")
    sid = 0

    def add_staff(unit, role, title, province):
        nonlocal sid
        sid += 1
        dist = unit if unit["kind"] == "district" else next(d for d in w.districts if d["province"] == province)
        name = person(w, r, province)
        rel_sur = name.split()[-1] if r.random() < 0.6 else r.choice(w._sur[province])
        s = dict(staff_id=sid, name=name, unit_id=unit["unit_id"], role=role, title=title,
                 start_date=(dt.date(w.year, 1, 1) - dt.timedelta(days=r.randint(200, 6000))).isoformat(),
                 home_address=home(w, r, dist), emergency_contact=f"{r.choice(w._first)} {rel_sur}",
                 emergency_phone=phone(r, w._area[province]), _province=province, _districts=[])
        w.staff.append(s)
        return s

    hq_p = w.units[0]["province"]
    add_staff(w.units[0], "approver", "Procurement Director", hq_p)
    for p in w.provinces:
        ds = [d for d in w.districts if d["province"] == p["name"]]
        add_staff(p, "approver", "Head of Procurement Unit", p["name"])
        n_off = 2 if len(ds) > 2 else 1
        offs = [add_staff(p, "officer", r.choice(["Procurement Officer", "Senior Procurement Officer"]), p["name"]) for _ in range(n_off)]
        for i, d in enumerate(ds):
            offs[i % n_off]["_districts"].append(d["unit_id"])
            for _ in range(1 + (r.random() < 0.5)):
                add_staff(d, "requester", r.choice(["Site Engineer", "Programme Manager", "Facilities Manager"]), p["name"])


# ------------------------------------------------------------------------------------------------ the market
def build_market(w: World):
    r = w.r("market")
    stems = [p + s for p in half(PLACE_PRE, w.split) for s in STEM_SUF]
    r.shuffle(stems)
    used = set()
    pre = half(PLACE_PRE, w.split)
    for i in range(r.randint(2, 3)):        # bid-writing services: one author per writer is on many firms' bids
        nm = f"{stems.pop()} {r.choice(['Tender Services', 'Bid Partners', 'Proposal House', 'Tender Desk'])}"
        w.writers.append(dict(name=nm, authors=[person(w, r, r.choice(w.provinces)["name"]) for _ in range(2)],
                              ip=f"81.{r.randint(10, 250)}.{r.randint(0, 255)}.{r.randint(2, 250)}", clients=[]))
    for i in range(2):                       # registered agents: one address, many unrelated firms
        d = r.choice(w.districts)
        w.agents.append(dict(address=f"Suite {r.randint(2, 40)}, {r.choice(pre)}house Business Centre, {d['name']}",
                             phone=phone(r, w._area[d['province']]), clients=[]))
    fid = 0
    regs = []
    for p in w.provinces:
        ds = [d for d in w.districts if d["province"] == p["name"]]
        for kind in w.kinds:
            thin = r.random() < 0.25
            n = r.randint(3, 4) if thin else r.randint(5, 10)
            for _ in range(n):
                fid += 1
                rr = w.r("firm", fid)
                d = rr.choice(ds)
                form = rr.choice(KIND_FORMS[kind])
                officer_sur = {s["name"].split()[-1] for s in w.staff if s.get("_province") == p["name"] and s["role"] in ("officer", "approver")}
                owner_sur = rr.choice([x for x in w._sur[p["name"]] if x not in officer_sur] or w._sur[p["name"]])
                style = rr.random()
                name = (f"{owner_sur} & Sons {form}" if style < 0.15 else f"{owner_sur} {form}" if style < 0.25 else f"{stems.pop()} {form}")
                while name.lower() in used:
                    name = f"{stems.pop()} {form}"
                used.add(name.lower())
                size = rr.choices(["micro", "small", "medium", "large"], [0.25, 0.4, 0.25, 0.1])[0]
                f = dict(firm_id=fid, name=name, district_id=d["unit_id"], province=p["name"], kind=kind,
                         size_class=size, registered_on=(dt.date(w.year, 1, 1) - dt.timedelta(days=rr.randint(300, 6000))).isoformat(),
                         status="active", group_name=None,
                         _eff=math.exp(rr.gauss(0, 0.06)), _margin=rr.uniform(0.04, 0.12),
                         _cap={"micro": 1, "small": 2, "medium": 4, "large": 8}[size] * MEDIAN[kind] * 2.5,
                         _habit=rr.choice([rr.uniform(20, 70), rr.uniform(0.3, 6), rr.uniform(0.3, 6)]),
                         _round=rr.choice([1, 10, 100, 1000]), _bank=rr.choices(BANKS, [0.4, 0.35, 0.1, 0.1, 0.05])[0],
                         _ip=f"{rr.randint(60, 220)}.{rr.randint(0, 255)}.{rr.randint(0, 255)}.{rr.randint(2, 250)}",
                         _writer=None, _thin=thin, _owner_sur=owner_sur, _backlog=[], _new=False)
                f["email"] = "info@" + "".join(ch for ch in name.lower().split(" &")[0].split()[0] if ch.isalpha()) + rr.choice([".com", ".net", ".co"])
                if size in ("micro", "small") and rr.random() < 0.3:
                    wr = rr.choice(w.writers)
                    f["_writer"] = wr["name"]
                    wr["clients"].append(fid)
                if rr.random() < 0.12:
                    ag = rr.choice(w.agents)
                    f["address"], f["phone"] = ag["address"], ag["phone"]
                    ag["clients"].append(fid)
                else:
                    f["address"] = unit_address(w, rr, d)
                    f["phone"] = phone(rr, w._area[p["name"]])
                w.firms.append(f)
                regs.append(f)
                add_people(w, f, rr, owner_sur)
    for f in sorted(regs, key=lambda f: f["registered_on"]):
        f["reg_no"] = f"R-{w.year - 2000:02d}{len([g for g in regs if g['registered_on'] < f['registered_on']]) + 1:04d}"
        f["tax_id"] = f"{w.r('tax', f['firm_id']).randint(10, 99)}-{w.r('tax2', f['firm_id']).randint(1000000, 9999999)}"
    # declared groups: one owner, two firms, registered as a group; they never bid one tender apart (R5)
    for gi in range(r.randint(1, 2)):
        p = r.choice(w.provinces)
        cands = [f for f in w.firms if f["province"] == p["name"] and not f["group_name"] and f["size_class"] in ("medium", "large")]
        if len(cands) < 2:
            continue
        a, b = r.sample(cands, 2)
        g = f"{a['_owner_sur']} Group"
        a["group_name"] = b["group_name"] = g
        own = next(x for x in w.people if x["firm_id"] == a["firm_id"] and x["role"] == "owner")
        w.people.append(dict(person_id=len(w.people) + 1, firm_id=b["firm_id"], name=own["name"], role="owner", address=own["address"],
                             phone=own["phone"], from_date=b["registered_on"]))
        for f in (a, b):
            w.event("declared_group", "firms", f["firm_id"], f"{a['name']} and {b['name']} are one declared group ({g}); they never bid one tender apart")
    for wr in w.writers:
        for fid_ in wr["clients"]:
            w.event("bid_writer", "firms", fid_, f"writes its bids through {wr['name']}, which writes for {len(wr['clients'])} firms")
    for ag in w.agents:
        for fid_ in ag["clients"]:
            w.event("registered_agent", "firms", fid_, f"registered at {ag['address']}, a business centre that hosts {len(ag['clients'])} firms")
    for p in w.provinces:
        for kind in w.kinds:
            fs = [f for f in w.firms if f["province"] == p["name"] and f["kind"] == kind]
            if len(fs) <= 4:
                for f in fs:
                    w.event("thin_market", "firms", f["firm_id"], f"{kind} in {p['name']} has only {len(fs)} registered firms, so the same few bid every time")


def new_firm(w: World, r: random.Random, province: str, kind: str, district_id: int, registered: dt.date) -> dict:
    """A firm registered during the year: honest newcomers, and a scheme's covers, are made the same way."""
    used = {f["name"].lower() for f in w.firms}
    while True:
        name = f"{r.choice(half(PLACE_PRE, w.split))}{r.choice(STEM_SUF)} {r.choice(KIND_FORMS[kind])}"
        if name.lower() not in used:
            break
    d = w.unit(district_id)
    f = dict(firm_id=len(w.firms) + 1, name=name, district_id=district_id, province=province, kind=kind, size_class=r.choice(["micro", "small"]),
             registered_on=registered.isoformat(), status="active", group_name=None, _eff=math.exp(r.gauss(0.02, 0.06)), _margin=r.uniform(0.05, 0.12),
             _cap=MEDIAN[kind] * 3, _habit=r.uniform(0.3, 6), _round=r.choice([10, 100]), _bank=r.choice(BANKS[:3]),
             _ip=f"{r.randint(60, 220)}.{r.randint(0, 255)}.{r.randint(0, 255)}.{r.randint(2, 250)}", _writer=None, _thin=False,
             _owner_sur=r.choice(w._sur[province]), _backlog=[], _new=True,
             address=unit_address(w, r, d), phone=phone(r, w._area[province]),
             tax_id=f"{r.randint(10, 99)}-{r.randint(1000000, 9999999)}")
    f["email"] = "info@" + "".join(ch for ch in name.lower().split()[0] if ch.isalpha()) + r.choice([".com", ".net"])
    w.firms.append(f)
    add_people(w, f, r, f["_owner_sur"])
    return f


def honest_newcomers(w: World):
    r = w.r("newcomers")
    for i in range(r.randint(4, 8)):
        p = r.choice(w.provinces)
        d = r.choice([x for x in w.districts if x["province"] == p["name"]])
        f = new_firm(w, w.r("newcomer", i), p["name"], r.choice(w.kinds), d["unit_id"], dt.date(w.year, r.randint(1, 9), r.randint(1, 28)))
        w.event("new_firm", "firms", f["firm_id"], f"{f['name']} registered in {f['registered_on'][:7]} and started bidding; new firms often lose their first bids")


def unit_address(w: World, r: random.Random, d: dict) -> str:
    while True:
        a = f"Unit {r.randint(1, 60)}, {r.choice(STREETS)} Road, {d['name']}"
        if a not in w._addresses:
            w._addresses.add(a)
            return a


def add_people(w: World, f: dict, rr: random.Random, owner_sur: str):
    d = w.unit(f["district_id"])
    def new(role, name):
        taken = w.__dict__.setdefault("_staff_names", {s["name"] for s in w.staff} | {s["emergency_contact"] for s in w.staff})
        while name in taken:
            name = f"{rr.choice(w._first)} {name.split()[-1]}"
        w.people.append(dict(person_id=len(w.people) + 1, firm_id=f["firm_id"], name=name, role=role, address=home(w, rr, d),
                             phone=phone(rr, w._area[f["province"]]), from_date=f["registered_on"]))
        return w.people[-1]
    own = new("owner", person(w, rr, f["province"], owner_sur))
    di = own if f["size_class"] == "micro" else new("director", person(w, rr, f["province"]))
    if di is own:
        w.people.append(dict(own, person_id=len(w.people) + 1, role="director"))
    est = new("contact", person(w, rr, f["province"]))
    f["_estimator"] = rr.choice([est["name"], di["name"]])


def build_prices(w: World):
    r = w.r("prices")
    level = r.uniform(0.85, 1.2)
    for k in w.kinds:
        for code, desc, uom, rate, share in ITEMS[k]:
            w.rates.append(dict(item_code=code, kind=k, description=desc, uom=uom, rate=round(rate * level, 2), _share=share))
    spike = next((s for s in w.stories if s["kind"] == "cost_spike"), None)
    for k in w.kinds:
        for p in w.provinces:
            pe = r.uniform(0.95, 1.08)
            for m in range(1, 13):
                v = 100 * pe * (1.003 ** m)
                if spike and spike["category"] == k and spike["start"] <= m <= spike["end"]:
                    mid = (spike["start"] + spike["end"]) / 2
                    v *= 1 + spike["peak"] * (1 - abs(m - mid) / (spike["end"] - spike["start"] + 1) * 1.2)
                w.index[(k, p["name"], m)] = round(v, 2)


# ------------------------------------------------------------------------------------------------ the year's stories
def pick_stories(w: World):
    r = w.r("stories")
    kinds = ["cost_spike", "floods", "new_entrant", "merger", "year_end_rush", "debarment"]
    chosen = r.sample(kinds, r.randint(3, 5))
    if "year_end_rush" not in chosen and r.random() < 0.6:
        chosen.append("year_end_rush")
    for k in chosen:
        p = r.choice(w.provinces)["name"]
        if k == "cost_spike":
            cat = r.choice([c for c in w.kinds if c in WORKS] or w.kinds)
            s = r.randint(2, 7)
            w.stories.append(dict(kind=k, category=cat, start=s, end=s + r.randint(3, 5), peak=r.uniform(0.12, 0.22),
                                  text=f"{cat.capitalize()} costs spiked (bitumen, steel or labour) from month {s}: the cost index rose and estimates lagged"))
        elif k == "floods":
            s = r.randint(3, 10)
            w.stories.append(dict(kind=k, province=p, start=s, end=s + 1, ref=f"EM-{w.year}-0{r.randint(1, 4)}",
                                  text=f"Floods in {p}: an emergency was declared and direct awards up to $1 million were allowed for repairs"))
        elif k == "new_entrant":
            w.stories.append(dict(kind=k, province=p, start=r.randint(3, 8), text=f"A large contractor from another province began bidding in {p}"))
        elif k == "merger":
            w.stories.append(dict(kind=k, province=p, start=r.randint(3, 9), text=f"Two contractors in {p} merged into one declared group"))
        elif k == "year_end_rush":
            w.stories.append(dict(kind=k, start=11, end=12, text="Year-end budget rush: many small direct purchases in November and December, some just under the threshold"))
        elif k == "debarment":
            w.stories.append(dict(kind=k, province=p, start=r.randint(4, 9), text=f"A firm in {p} was debarred for false documents"))


def apply_market_stories(w: World):
    for s in w.stories:
        r = w.r("story", s["kind"])
        if s["kind"] == "new_entrant":
            big = [f for f in w.firms if f["province"] != s["province"] and f["size_class"] == "large" and f["kind"] in WORKS]
            if big:
                f = r.choice(big)
                f["_enters"] = (s["province"], s["start"])
                s["firm_id"] = f["firm_id"]
                w.event("new_entrant", "firms", f["firm_id"], f"{f['name']} entered {s['province']} from month {s['start']}, bidding low to win work")
        elif s["kind"] == "merger":
            fs = [f for f in w.firms if f["province"] == s["province"] and not f["group_name"] and f["kind"] in WORKS]
            pairs = [(a, b) for a in fs for b in fs if a["firm_id"] < b["firm_id"] and a["kind"] == b["kind"]]
            if pairs:
                a, b = r.choice(pairs)
                g = f"{a['_owner_sur']} {b['name'].split()[0]} Group"
                for f in (a, b):
                    f["_group_from"] = (g, s["start"])
                    w.event("merger", "firms", f["firm_id"], f"{a['name']} and {b['name']} merged into {g} from month {s['start']}; they stop bidding against each other")
                s["firms"] = [a["firm_id"], b["firm_id"]]
        elif s["kind"] == "debarment":
            fs = [f for f in w.firms if f["province"] == s["province"]]
            f = r.choice(fs)
            f["_debarred"] = s["start"]
            s["firm_id"] = f["firm_id"]
            w.event("debarment", "firms", f["firm_id"], f"{f['name']} was debarred in month {s['start']} and bid no more")


# ------------------------------------------------------------------------------------------------ needs and tenders
def title_for(w: World, r: random.Random, kind: str, district: dict) -> str:
    return r.choice(TITLES[kind]).format(road=f"R-{r.randint(100, 899)}", a=r.randint(1, 30), b=r.randint(31, 60),
                                         place=district["name"], district=district["name"], facility=r.choice(FACILITIES),
                                         street=r.choice(STREETS))


def build_needs(w: World):
    floods = [s for s in w.stories if s["kind"] == "floods"]
    rush = any(s["kind"] == "year_end_rush" for s in w.stories)
    nid = 0
    for d in w.districts:
        reqs = [s for s in w.staff if s["unit_id"] == d["unit_id"]]
        for kind in w.kinds:
            r = w.r("needs", d["unit_id"], kind)
            n = max(1, int(round(r.gauss(NEEDS_PER_DISTRICT[kind], 1.5))))
            extra = []
            if rush and kind in ("facilities services", "electrical works", "building works"):
                extra = [("rush", None)] * r.randint(1, 3)
            for fl in floods:
                if fl["province"] == d["province"] and kind in ("road works", "water works"):
                    extra += [("flood", fl)] * r.randint(1, 3)
            for i, (tag, fl) in enumerate([(None, None)] * n + extra):
                nid += 1
                if tag == "rush":
                    day = dt.date(w.year, r.choice([11, 12]), r.randint(1, 20))
                    est = w.T1 * r.uniform(0.7, 0.995)
                elif tag == "flood":
                    day = dt.date(w.year, fl["start"], r.randint(1, 25))
                    est = MEDIAN[kind] * math.exp(r.gauss(0, 0.6))
                else:
                    day = dt.date(w.year, r.randint(1, 11), r.randint(1, 28))
                    est = MEDIAN[kind] * math.exp(r.gauss(0, 1.0))
                est = round(min(est, 6_000_000) * w.idx(kind, d["province"], day) / 100, -2)
                w.needs.append(dict(need_id=nid, unit_id=d["unit_id"], category=kind, title=title_for(w, r, kind, d),
                                    estimate=est, raised_by=r.choice(reqs)["staff_id"], raised_on=day.isoformat(), _tag=tag, _flood=fl))


def procedure(w: World, est: float) -> str:
    return "direct" if est < w.T1 else "rfq" if est < w.T2 else "open"


def build_tenders(w: World):
    for n in w.needs:
        r = w.r("tender", n["need_id"])
        d = w.unit(n["unit_id"])
        off = next(s for s in w.staff if s["role"] == "officer" and n["unit_id"] in s["_districts"])
        proc = "emergency" if n["_tag"] == "flood" else procedure(w, n["estimate"])
        notice = wday(add(dt.date.fromisoformat(n["raised_on"]), r.randint(3, 15)))
        days = {"direct": 7, "emergency": 3, "rfq": 10, "open": 21}[proc]
        deadline = dt.datetime.combine(wday(add(notice, days)), dt.time(12, 0))
        w.tenders.append(dict(need_id=n["need_id"], unit_id=d["unit_id"], province=d["province"], officer_id=off["staff_id"],
                              procedure=proc, category=n["category"], title=n["title"], notice_date=notice, deadline_at=deadline,
                              estimate=n["estimate"], status="open", emergency_ref=n["_flood"]["ref"] if n["_flood"] else None,
                              _key=f"n{n['need_id']}", _plan=None, _est_month=int(n["raised_on"][5:7])))


def number_tenders(w: World):
    w.tenders.sort(key=lambda t: (t["notice_date"], t["_key"]))
    for i, t in enumerate(w.tenders, start=1):
        t["tender_id"] = i
        t["tender_no"] = f"T-{w.year}-{i:04d}"


# ------------------------------------------------------------------------------------------------ bidding
def eligible(w: World, t: dict) -> list:
    m = t["notice_date"].month
    out = []
    for f in w.firms:
        if f["kind"] != t["category"] or f["registered_on"] >= t["notice_date"].isoformat() or f.get("_cover") or f.get("_dup"):
            continue
        if f.get("_debarred") and m >= f["_debarred"]:
            continue
        if f["province"] == t["province"] or (f.get("_enters") and f["_enters"][0] == t["province"] and m >= f["_enters"][1]):
            out.append(f)
    return out


def room(f: dict, d: dt.date) -> float:
    load = sum(v for end, v in f["_backlog"] if end >= d)
    return max(0.0, 1 - load / f["_cap"])


def honest_price(w: World, t: dict, f: dict) -> float:
    r = w.r("price", t["_key"], f["firm_id"])
    month_est = t.get("_est_month") or t["notice_date"].month
    ratio = w.idx(t["category"], t["province"], t["notice_date"]) / w.idx(t["category"], t["province"], dt.date(w.year, month_est, 1))
    full = 1 - room(f, t["notice_date"])
    dist = w.km(f["district_id"], t["unit_id"])
    entrant = 0.92 if f.get("_enters") and f["_enters"][0] == t["province"] else 1.0
    p = t["estimate"] * ratio * f["_eff"] * (1 + f["_margin"] + 0.08 * full) * (1 + 0.01 * dist / 25) * math.exp(r.gauss(0, 0.04)) * entrant
    return round(p / f["_round"]) * f["_round"] if p > 5 * f["_round"] else round(p, 2)


def officer_pick(w: World, t: dict, fs: list, k: int, salt: str) -> list:
    """Officers pick firms they know: near, and their own habitual picks weigh more (honest habit, a look-alike)."""
    r = w.r("pick", t["_key"], salt)
    off = w.staff[t["officer_id"] - 1]
    fav = w.r("habit", off["staff_id"], t["category"])
    favs = set(f["firm_id"] for f in fav.sample(fs, min(2, len(fs)))) if fs else set()
    pool = list(fs)
    out = []
    while pool and len(out) < k:
        wts = [(3.0 if f["firm_id"] in favs else 1.0) * math.exp(-w.km(f["district_id"], t["unit_id"]) / 80) * (0.3 + room(f, t["notice_date"])) for f in pool]
        f = r.choices(pool, wts)[0]
        out.append(f)
        pool.remove(f)
    return out


def bid_meta(w: World, t: dict, f: dict, r: random.Random) -> dict:
    hours = max(0.05, f["_habit"] * math.exp(r.gauss(0, 0.35)))
    at = t["deadline_at"] - dt.timedelta(hours=hours)
    wr = next((x for x in w.writers if x["name"] == f["_writer"]), None)
    if wr and r.random() < 0.75:
        ip, author = wr["ip"], r.choice(wr["authors"])
    else:
        ip, author = f["_ip"], f["_estimator"]
    return dict(submitted_at=at.replace(microsecond=0), upload_ip=ip, file_author=author)


def writer_asks(w: World, t: dict, fs: list, invited: list) -> tuple[list, set]:
    """A bid-writing service on a quotation for one client asks for another of its clients in the market too: honest firms
    that ask to be invited together, again and again (the look-alike of a favourite and its covers)."""
    have = {f["firm_id"] for f in invited}
    for f in list(invited):
        wr = next((x for x in w.writers if x["name"] == f.get("_writer")), None)
        if not wr:
            continue
        rate = w.r("writer_rate", wr["name"]).uniform(0.45, 0.85)
        others = [c for c in fs if c.get("_writer") == wr["name"] and c["firm_id"] not in have]
        rr = w.r("writer_ask", t["_key"], wr["name"])
        if others and rr.random() < rate:
            c = min(others, key=lambda c: w.km(c["district_id"], t["unit_id"]) + rr.random() * 30)
            w.event("writer_asked", "tenders", t["tender_id"], f"{wr['name']} asked for its clients {f['name']} and {c['name']} to be invited")
            return invited + [c], {f["firm_id"], c["firm_id"]}
    return invited, set()


def run_bidding(w: World):
    """Each tender in date order: who is invited, who bids, at what price; plans change decisions on their tenders."""
    for t in sorted(w.tenders, key=lambda t: t["notice_date"]):
        if t["status"] == "withdrawn":
            continue
        fs = eligible(w, t)
        r = w.r("bidding", t["_key"])
        m = t["notice_date"].month
        grouped = lambda f: f.get("group_name") or (f.get("_group_from") and m >= f["_group_from"][1] and f["_group_from"][0])
        if t["procedure"] == "direct" and not t["_plan"] and fs:
            first = officer_pick(w, t, fs, 1, "direct")
            if first and honest_price(w, t, first[0]) >= w.T1:      # the quote is over the limit: the officer runs a quotation instead
                t["procedure"] = "rfq"
                t["deadline_at"] = dt.datetime.combine(wday(add(t["notice_date"], 10)), dt.time(12, 0))
                w.event("rerun_as_rfq", "tenders", t["tender_id"], "the direct quote came in over the limit, so the officer ran a request for quotations instead")
        if t["procedure"] in ("direct", "emergency"):
            chosen = officer_pick(w, t, fs, 1, "direct") if fs else []
            invited = []
        elif t["procedure"] == "rfq":
            invited = officer_pick(w, t, fs, r.randint(3, 4), "rfq")
            invited, t["_writer_asked"] = writer_asks(w, t, fs, invited)
            chosen = [f for f in invited if w.r("answer", t["_key"], f["firm_id"]).random() < 0.55 + 0.4 * room(f, t["notice_date"])]
        else:
            invited = []
            chosen = [f for f in fs if w.r("answer", t["_key"], f["firm_id"]).random() < 0.25 + 0.5 * room(f, t["notice_date"])]
        seen_groups, honest_set = set(), []
        for f in chosen:            # R5: a declared group bids once per tender
            g = grouped(f)
            if g and g in seen_groups:
                continue
            if g:
                seen_groups.add(g)
            honest_set.append(f)
        bids = []
        for f in honest_set:
            rb = w.r("bid", t["_key"], f["firm_id"])
            b = dict(firm=f, price=honest_price(w, t, f), status="valid", reject_reason=None, **bid_meta(w, t, f, rb), _planted=False)
            if t["procedure"] in ("rfq", "open") and rb.random() < 0.05:
                b["status"], b["reject_reason"] = "rejected", rb.choice(REJECT)
                if b["reject_reason"] == "late submission":          # a late bid really came in after the deadline
                    b["submitted_at"] = (t["deadline_at"] + dt.timedelta(minutes=rb.randint(4, 180))).replace(microsecond=0)
            elif t["procedure"] == "open" and rb.random() < 0.006:
                b["status"], b["reject_reason"] = "withdrawn", "withdrew after the deadline: pricing error found"
            bids.append(b)
        t["_invited"] = list(invited)
        ra = w.r("asked", t["_key"])          # firms may ask to be on a quotation's list; new firms often do (and count toward the three)
        t["_asked"] = {f["firm_id"] for f in invited
                       if ra.random() < (0.5 if (t["notice_date"] - dt.date.fromisoformat(f["registered_on"])).days < 150 else 0.1)}
        t["_asked"] |= t.pop("_writer_asked", set())
        for b in bids:
            w.honest.append(dict(tender_id=t["tender_id"], firm_id=b["firm"]["firm_id"], honest_price=b["price"], honest_status=b["status"]))
        if t["_plan"]:
            bids = t["_plan"].on_bids(w, t, bids, fs)
        record(w, t, bids)


def record(w: World, t: dict, bids: list):
    for f in t["_invited"]:
        w.invitations.append(dict(tender_id=t["tender_id"], firm_id=f["firm_id"], invited_on=t["notice_date"].isoformat(),
                                  asked=int(f["firm_id"] in t.get("_asked", ()))))
    valid = sorted([b for b in bids if b["status"] == "valid"], key=lambda b: b["price"])
    for i, b in enumerate(valid, start=1):
        b["rank"] = i
    if not valid:
        t["status"] = "no_bids" if not bids else "failed"
    else:
        t["status"] = "awarded"
    for b in sorted(bids, key=lambda b: b["submitted_at"]):
        b["bid_key"] = len(w.bids)
        f = b["firm"]
        paper = t["procedure"] in ("direct", "emergency")
        name = f["name"]
        nr = w.r("noise1", t["tender_id"], f["firm_id"])
        if paper and nr.random() < 0.08:          # N1: a name typed by hand at a paper quote
            name = typo(nr, name)
            w.event("N1", "bids", len(w.bids) + 1, "firm name typed by hand on a paper quote")
        w.bids.append(dict(bid_id=len(w.bids) + 1, tender_id=t["tender_id"], firm_id=f["firm_id"], bidder_name=name, price=round(b["price"], 2),
                           submitted_at=b["submitted_at"].isoformat(sep=" "), upload_ip=None if paper else b["upload_ip"],
                           file_author=None if paper else b["file_author"], security_bank=f["_bank"] if t["procedure"] == "open" and b["status"] != "rejected" else None,
                           status=b["status"], reject_reason=b["reject_reason"], rank=b.get("rank"), channel="paper" if paper else "portal",
                           _planted=b["_planted"]))
        if b["_planted"]:
            w.case_rows.append(dict(case_id=b["_planted"], table_name="bids", row_id=len(w.bids), role="created"))
        bid_items(w, t, w.bids[-1], f)
        if b["status"] in ("rejected", "withdrawn"):
            w.event("rejected_bid" if b["status"] == "rejected" else "withdrawal", "bids", len(w.bids), f"{b['status']}: {b['reject_reason']}")
    if valid:
        win = valid[0]
        f = win["firm"]
        signed = wday(add(t["deadline_at"].date(), w.r("sign", t["tender_id"]).randint(10, 25)))
        dur = 30 + int(150 * min(1.0, t["estimate"] / 1_000_000))
        f["_backlog"].append((add(signed, dur), win["price"]))
        cid = len(w.contracts) + 1
        w.contracts.append(dict(contract_id=cid, contract_no=f"C-{w.year}-{cid:04d}", tender_id=t["tender_id"], firm_id=f["firm_id"],
                                value=round(win["price"], 2), signed_on=signed.isoformat(), end_on=add(signed, dur).isoformat()))
        if win["_planted"]:
            w.case_rows.append(dict(case_id=win["_planted"], table_name="contracts", row_id=cid, role="created"))
        sr = w.r("sub", t["tender_id"])
        if t["category"] in WORKS and t["procedure"] in ("rfq", "open") and sr.random() < 0.2:
            others = [x for x in w.firms if x["province"] == t["province"] and x["firm_id"] != f["firm_id"]]
            sub = sr.choice(others) if others else None
            if sub:
                w.subcontracts.append(dict(subcontract_id=len(w.subcontracts) + 1, contract_id=cid, firm_id=sub["firm_id"],
                                           share_pct=round(sr.uniform(8, 18), 1), scope=sr.choice(SPECIALIST[t["category"]]),
                                           approved_on=add(signed, sr.randint(0, 40)).isoformat()))
                w.event("specialist_subcontract", "subcontracts", len(w.subcontracts), f"a specialist trade ({w.subcontracts[-1]['scope']}) the winner does not do itself")
        if t["_plan"]:
            t["_plan"].on_award(w, t, win, cid)


def typo(r: random.Random, s: str) -> str:
    i = r.randint(1, max(1, len(s) - 2))
    return s[:i] + s[i + 1] + s[i] + s[i + 2:] if len(s) > 3 else s


def bid_items(w: World, t: dict, b: dict, f: dict):
    r = w.r("items", b["bid_id"])
    rows = [x for x in w.rates if x["kind"] == t["category"]]
    pick = r.sample(rows, r.randint(3, len(rows)))
    tot = sum(x["_share"] for x in pick)
    for x in pick:
        part = b["price"] * x["_share"] / tot
        rate = x["rate"] * f["_eff"] * math.exp(r.gauss(0, 0.08))
        if f.get("_rate_book"):                     # a shared rate book (planted): one firm's rates on several firms' bids
            rate = x["rate"] * f["_rate_book"]
        qty = max(1, round(part / rate))
        rate = round(part / qty, 2)
        w.items.append(dict(bid_item_id=len(w.items) + 1, bid_id=b["bid_id"], item_code=x["item_code"], description=x["description"],
                            qty=qty, uom=x["uom"], rate=rate, amount=round(qty * rate, 2)))


def noise(w: World):
    r = w.r("noise")
    for f in w.firms:
        if r.random() < 0.03:
            f["tax_id"] = None
            w.event("N5", "firms", f["firm_id"], "registered without a tax id")
    for p in w.people:
        if r.random() < 0.15:
            p["phone"] = restyle(r, p["phone"])
    for f in r.sample(w.firms, min(2, len(w.firms))):     # N4: one firm registered twice by the registry
        dup = dict(f, firm_id=len(w.firms) + 1, name=f["name"].upper(), reg_no=f"R-{w.year - 2000:02d}9{f['firm_id']:03d}",
                   registered_on=add(dt.date.fromisoformat(f["registered_on"]), r.randint(200, 900)).isoformat(), _dup=f["firm_id"], _backlog=[])
        w.firms.append(dup)
        w.event("N4", "firms", dup["firm_id"], f"a second registry record for {f['name']} (firm {f['firm_id']}); it never bids")


# ------------------------------------------------------------------------------------------------ the books
OBSERVED = {
    "units": ["unit_id", "kind", "name", "parent_id", "province", "x_km", "y_km"],
    "staff": ["staff_id", "name", "unit_id", "role", "title", "start_date", "home_address", "emergency_contact", "emergency_phone"],
    "firms": ["firm_id", "reg_no", "name", "tax_id", "address", "district_id", "province", "phone", "email", "kind", "size_class", "group_name",
              "registered_on", "status"],
    "firm_people": ["person_id", "firm_id", "name", "role", "address", "phone", "from_date"],
    "schedule_rates": ["item_code", "kind", "description", "uom", "rate"],
    "cost_index": ["category", "province", "month", "idx"],
    "needs": ["need_id", "unit_id", "category", "title", "estimate", "raised_by", "raised_on"],
    "tenders": ["tender_id", "tender_no", "need_id", "unit_id", "province", "officer_id", "procedure", "category", "title", "notice_date",
                "deadline_at", "estimate", "status", "emergency_ref"],
    "invitations": ["invitation_id", "tender_id", "firm_id", "invited_on", "asked"],
    "bids": ["bid_id", "tender_id", "firm_id", "bidder_name", "price", "submitted_at", "channel", "upload_ip", "file_author",
             "security_bank", "status", "reject_reason", "rank"],
    "bid_items": ["bid_item_id", "bid_id", "item_code", "description", "qty", "uom", "rate", "amount"],
    "contracts": ["contract_id", "contract_no", "tender_id", "firm_id", "value", "signed_on", "end_on"],
    "subcontracts": ["subcontract_id", "contract_id", "firm_id", "share_pct", "scope", "approved_on"],
}
AUDIT = {"units": "system:setup", "staff": "system:hr", "firms": "registry", "firm_people": "registry", "schedule_rates": "system:setup",
         "cost_index": "system:statistics", "needs": "raised_by", "tenders": "officer_id", "invitations": "officer", "bids": "portal",
         "bid_items": "portal", "contracts": "officer", "subcontracts": "officer"}


def rows_for(w: World, table: str) -> list[dict]:
    if table == "cost_index":
        return [dict(category=k, province=p, month=f"{w.year}-{m:02d}", idx=v) for (k, p, m), v in sorted(w.index.items())]
    if table == "invitations":
        return [dict(inv, invitation_id=i) for i, inv in enumerate(w.invitations, start=1)]
    src = {"units": w.units, "staff": w.staff, "firms": w.firms, "firm_people": w.people, "schedule_rates": w.rates, "needs": w.needs,
           "tenders": w.tenders, "bids": w.bids, "bid_items": w.items, "contracts": w.contracts, "subcontracts": w.subcontracts}[table]
    return src


def audit_of(w: World, table: str, row: dict) -> tuple[str, str]:
    by = AUDIT[table]
    tend = {t["tender_id"]: t for t in w.tenders}
    if by == "raised_by":
        return str(row["raised_by"]), f"{row['raised_on']} 09:{w.r('a', table, row['need_id']).randint(0, 59):02d}"
    if by == "officer_id":
        return str(row["officer_id"]), f"{row['notice_date']} 10:{w.r('a', table, row['tender_id']).randint(0, 59):02d}"
    if by == "officer":
        t = tend[row["tender_id"]] if "tender_id" in row else tend[w.contracts[row["contract_id"] - 1]["tender_id"]]
        day = row.get("invited_on") or row.get("signed_on") or row.get("approved_on")
        return str(t["officer_id"]), f"{day} 11:{w.r('a', table, str(row)).randint(0, 59):02d}"
    if by == "portal":
        b = row if table == "bids" else w.bids[row["bid_id"] - 1]
        f = w.firms[b["firm_id"] - 1]
        if b["channel"] == "paper":
            return str(tend[b["tender_id"]]["officer_id"]), b["submitted_at"]
        return f"portal:{f['reg_no']}", b["submitted_at"]
    if by == "registry":
        f = row if table == "firms" else w.firms[row["firm_id"] - 1]
        return "registry", f"{row.get('registered_on') or row.get('from_date')} 14:00"
    return by, f"{w.year}-01-01 06:00"


def write(w: World, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    for name in ("observed.db", "truth.db"):
        (out / name).unlink(missing_ok=True)
    obs = sqlite3.connect(out / "observed.db")
    tru = sqlite3.connect(out / "truth.db")
    for table, cols in OBSERVED.items():
        rows = rows_for(w, table)
        full = cols + ["created_by", "created_at"]
        vals = []
        for row in rows:
            by, at = audit_of(w, table, row)
            vals.append([iso(row.get(c)) for c in cols] + [by, at])
        for con in (obs, tru):
            con.execute(f"CREATE TABLE {table} ({', '.join(full)})")
            con.executemany(f"INSERT INTO {table} VALUES ({','.join('?' * len(full))})", vals)
    # truth only
    tru.execute("CREATE TABLE firm_truth (firm_id, efficiency, margin, capacity_usd, bid_writer, upload_ip, estimator, thin_market)")
    tru.executemany("INSERT INTO firm_truth VALUES (?,?,?,?,?,?,?,?)",
                    [(f["firm_id"], round(f["_eff"], 4), round(f["_margin"], 4), round(f["_cap"]), f["_writer"], f["_ip"], f.get("_estimator"), f["_thin"]) for f in w.firms])
    tru.execute("CREATE TABLE honest_bids (tender_id, firm_id, honest_price, honest_status)")
    tru.executemany("INSERT INTO honest_bids VALUES (?,?,?,?)", [(h["tender_id"], h["firm_id"], h["honest_price"], h["honest_status"]) for h in w.honest])
    tru.execute("CREATE TABLE loop_events (event_id, kind, table_name, row_id, reason)")
    tru.executemany("INSERT INTO loop_events VALUES (?,?,?,?,?)", [(i, e["kind"], e["table_name"], e["row_id"], e["reason"]) for i, e in enumerate(w.events, start=1)])
    tru.execute("CREATE TABLE case_rows (case_id, table_name, row_id, role)")
    tru.executemany("INSERT INTO case_rows VALUES (?,?,?,?)", [(c["case_id"], c["table_name"], c["row_id"], c["role"]) for c in w.case_rows])
    tru.execute("CREATE TABLE stories (kind, text)")
    tru.executemany("INSERT INTO stories VALUES (?,?)", [(s["kind"], s["text"]) for s in w.stories])
    for con in (obs, tru):
        for ix in ("bids(tender_id)", "bids(firm_id)", "bid_items(bid_id)", "tenders(unit_id)", "contracts(tender_id)", "firm_people(firm_id)"):
            con.execute(f"CREATE INDEX IF NOT EXISTS ix_{ix.replace('(', '_').replace(')', '')} ON {ix}")
    obs.execute("CREATE VIRTUAL TABLE search_index USING fts5(source_table UNINDEXED, row_id UNINDEXED, text, tokenize='trigram')")
    docs = []
    for t in w.tenders:
        docs.append(("tenders", t["tender_id"], t["title"]))
    for f in w.firms:
        docs.append(("firms", f["firm_id"], f"{f['name']} | {f['address']} | {f['phone']}"))
    for p in w.people:
        docs.append(("firm_people", p["person_id"], f"{p['name']} | {p['address']} | {p['phone']}"))
    for s in w.staff:
        docs.append(("staff", s["staff_id"], f"{s['name']} | {s['home_address']} | {s['emergency_contact']} | {s['emergency_phone']}"))
    for b in w.bids:
        if b["file_author"]:
            docs.append(("bids", b["bid_id"], f"{b['bidder_name']} | {b['file_author']}"))
    for s in w.subcontracts:
        docs.append(("subcontracts", s["subcontract_id"], s["scope"]))
    obs.executemany("INSERT INTO search_index VALUES (?,?,?)", docs)
    obs.commit()
    tru.commit()
    obs.close()
    tru.close()


def iso(v):
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat(sep=" ") if isinstance(v, dt.datetime) else v.isoformat()
    return v


def base(seed: int, split: str, attempt: int = 0) -> World:
    """Everything before bidding: the agency, people, market, prices, stories, needs and tenders."""
    w = World(seed=seed, split=split, attempt=attempt, key=f"{split}:{seed}:{attempt}")
    profile(w)
    people_pools(w)
    build_staff(w)
    pick_stories(w)
    build_market(w)
    honest_newcomers(w)
    apply_market_stories(w)
    build_prices(w)
    build_needs(w)
    build_tenders(w)
    return w
