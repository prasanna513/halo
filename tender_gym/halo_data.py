"""Halo datasets from the built worlds: one row per task, at the worlds' natural mix (about a fifth hold a case once bid
rotation is left out).

    python -m tender_gym.halo_data            # writes output/halo_data/{train,test}.jsonl and output/halo_eval.jsonl
    python -m tender_gym.halo_data natural    # writes output/halo_data/train_natural.jsonl (the r6 training order)

Columns: prompt (the task message the model sees), world (path under the worlds root), task (the task as JSON, its
answer key included: it reaches the environment as context, never the model), id, kind, has_case (for --group_by).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "output"


VAL_SEEDS = range(37, 49)               # 9 Dec: 12 training worlds held out of teacher data and training, to compare rounds of
                                        # teaching on (12 cover, 9 split, 87 clean tasks); the test worlds are read once, at the end
DROPPED_SCHEMES = {"bid_rotation"}     # 8 Dec 2026: Qwen3.5-9B showed a rotation's evidence in 0 of 36 tries, so its tasks give
                                        # GRPO no signal; clean tasks with honest turn-taking stay (they teach "not a finding")


def rows(split: str) -> list[dict]:
    """One row per task, leaving out the tasks whose scope holds a case of a dropped scheme."""
    out = []
    for w in sorted((ROOT / split).glob("seed*"), key=lambda p: int(p.name[4:])):
        scheme = {k["case_id"]: k["scheme"] for k in json.loads((w / "case_keys.json").read_text())}
        for line in (w / "tasks.jsonl").read_text().splitlines():
            t = json.loads(line)
            if any(scheme[c] in DROPPED_SCHEMES for c in t["key"]["cases"]):
                continue
            out.append(dict(prompt=t["message"], world=f"{split}/{w.name}", task=json.dumps(t), id=f"{split}/{w.name}/{t['task_id']}",
                            kind=t["kind"], has_case="case" if t["key"]["cases"] else "clean",
                            scheme="+".join(sorted({scheme[c] for c in t["key"]["cases"]})) or "clean"))
    return out


def main():
    d = ROOT / "halo_data"
    d.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        rs = rows(split)
        (d / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
        print(split, len(rs), "tasks,", sum(r["has_case"] == "case" for r in rs), "with a case")
    # The before/after eval set, outside the training data dir: every test case task and a fixed draw of clean ones from
    # all 12 test worlds (reported per group, and reweighted to the natural mix).
    import random
    te = [r for r in rows("test") if 1001 <= int(r["world"].split("seed")[1]) <= 1012]     # the 12 test worlds of the results
    case, clean = [r for r in te if r["has_case"] == "case"], [r for r in te if r["has_case"] == "clean"]
    pick = case + random.Random(7).sample(clean, min(len(clean), 64 - len(case)))
    (ROOT / "halo_eval.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pick))
    print("eval set", len(pick), "tasks:", len(case), "case +", len(pick) - len(case), "clean, from", len({r["world"] for r in pick}), "worlds")




def build_hard(run: str = "screen1", rows_total: int = 960, seed: int = 11) -> dict:
    """train_hard.jsonl: half fraud tasks, half hard clean tasks, unweighted (Ankit, 7 Dec: the test set keeps the natural
    mix, so a bias toward accusing shows there). A clean task is hard when a screened try accused someone on it: it looks
    like fraud and is not. Easy clean tasks, which the model already gets right, are left out."""
    import random
    r = random.Random(seed)
    all_rows = rows("train")
    tries = screen_tries(run)
    fraud = [x for x in all_rows if x["has_case"] == "case"]
    hard = [x for x in all_rows if x["has_case"] == "clean" and any(t["claimed"] for t in tries.get(x["id"], []))]
    half = rows_total // 2
    out = []
    for pool in (fraud, hard):
        out += [pool[i % len(pool)] for i in range(half)] if pool else []
    r.shuffle(out)
    (ROOT / "halo_data" / "train_hard.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
    info = {"fraud_tasks": len(fraud), "hard_clean_tasks": len(hard), "rows": len(out),
            "screened_tasks": len(tries), "screened_clean": sum(1 for x in all_rows if x["has_case"] == "clean" and x["id"] in tries)}
    (ROOT / "halo_data" / "train_hard.info.json").write_text(json.dumps(info, indent=1))
    return info


def screen_tries(run: str = "screen1", split: str = "train") -> dict:
    """Per task, the screened tries: score, whether the report was readable, how many cases it claimed beyond the key."""
    import glob
    out: dict = {}
    for f in glob.glob(str(ROOT / split / "seed*" / "runs" / run / "*.json")):
        d = json.loads(Path(f).read_text())
        g = d.get("grade") or {}
        if g.get("score") is None:
            continue
        tid = f"{split}/{Path(d['world']).name}/{d['task']['task_id']}"
        out.setdefault(tid, []).append({"score": g["score"], "readable": g.get("readable", True),
                                        "claimed": sum(1 for u in g.get("units", []) if u["kind"] == "claimed")})
    return out


def lookalike_families(task_id: str, feat: dict, sig: dict) -> set:
    """Which schemes the honest look-alikes in a clean task's scope resemble (task_features + hardness, both model-free)."""
    lk, h = feat[task_id]["lookalikes"], sig[task_id]
    fam = set()
    if lk.get("thin_market") or lk.get("declared_group") or lk.get("honest_loser") or (h["top_share"] >= 0.5 and h["top_wins"] >= 4):
        fam.add("rotation")
    if lk.get("writer_asked") or lk.get("bid_writer") or lk.get("registered_agent"):
        fam.add("cover")
    if (lk.get("year_end_rush") and h["near_limit"] >= 2) or h["repeated_titles"] >= 2 or lk.get("rerun_as_rfq"):
        fam.add("split")
    return fam


def build_curriculum(phases=((4, 4, "hard"), (5, 3, "hard"), (21, 2, "all")), per_step: int = 6, seed: int = 11) -> dict:
    """train_curriculum.jsonl, read in order (shuffle_dataset: false), one block of per_step tasks per step. Each phase is
    (steps, fraud tasks per step, which clean tasks): fraud-heavy first (Ankit, 7 Dec: teach the model to dig for fraud),
    then even, then close to the natural mix. "hard" clean tasks hold honest look-alikes of all three schemes in scope;
    "all" draws from every clean task, as the test set does. Unweighted."""
    import random
    r = random.Random(seed)
    feat = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "task_features_train.jsonl").read_text().splitlines()}
    sig = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "hardness_train.jsonl").read_text().splitlines()}
    all_rows = rows("train")
    fraud = [x for x in all_rows if x["has_case"] == "case"]
    clean_all = [x for x in all_rows if x["has_case"] == "clean"]
    clean_hard = [x for x in clean_all if len(lookalike_families(x["id"], feat, sig)) == 3]
    pools = {"fraud": fraud[:], "hard": clean_hard[:], "all": clean_all[:]}
    queues = {k: [] for k in pools}

    def draw(k):                         # without repeats until a pool is used up, then a fresh shuffle
        if not queues[k]:
            queues[k] = r.sample(pools[k], len(pools[k]))
        return queues[k].pop()
    out, plan = [], []
    for phase, (steps, n_fraud, clean_kind) in enumerate(phases, start=1):
        for _ in range(steps):
            block = [{**draw("fraud"), "phase": phase} for _ in range(n_fraud)] + \
                    [{**draw(clean_kind), "phase": phase} for _ in range(per_step - n_fraud)]
            r.shuffle(block)
            out += block
        plan.append(dict(phase=phase, steps=steps, fraud_per_step=n_fraud, clean_per_step=per_step - n_fraud, clean_from=clean_kind))
    (ROOT / "halo_data" / "train_curriculum.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
    info = dict(rows=len(out), per_step=per_step, plan=plan, fraud_tasks=len(fraud), hard_clean_tasks=len(clean_hard),
                all_clean_tasks=len(clean_all), distinct_tasks_used=len({x["id"] for x in out}))
    (ROOT / "halo_data" / "train_curriculum.info.json").write_text(json.dumps(info, indent=1))
    return info


def eval_set(seeds, n_tasks: int, out: str, seed: int = 7) -> dict:
    """An eval set on fresh test worlds (built first with `author --test-seeds`): every task with a case in those worlds and a
    fixed draw of their clean tasks, n_tasks in all; the recipe of halo_eval.jsonl. For judging on items nobody has seen."""
    import collections
    import random
    seeds = set(seeds)
    te = [r for r in rows("test") if int(r["world"].split("seed")[1]) in seeds]
    case, clean = [r for r in te if r["has_case"] == "case"], [r for r in te if r["has_case"] == "clean"]
    pick = case + random.Random(seed).sample(clean, max(0, min(len(clean), n_tasks - len(case))))
    Path(out).write_text("".join(json.dumps(r) + "\n" for r in pick))
    return dict(out=out, tasks=len(pick), by_scheme=dict(collections.Counter(r["scheme"] for r in pick)), worlds=len({r["world"] for r in pick}))


def build_val(n_tasks: int = 64, seed: int = 29) -> dict:
    """halo_val.jsonl: every task with a case in the validation worlds and a fixed draw of their clean tasks, n_tasks in all."""
    import random
    va = [r for r in rows("train") if int(r["world"].split("seed")[1]) in VAL_SEEDS]
    case, clean = [r for r in va if r["has_case"] == "case"], [r for r in va if r["has_case"] == "clean"]
    pick = case + random.Random(seed).sample(clean, n_tasks - len(case))
    (ROOT / "halo_val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pick))
    import collections
    return dict(tasks=len(pick), by_scheme=dict(collections.Counter(r["scheme"] for r in pick)), worlds=len({r["world"] for r in pick}))


def build_natural(steps: int = 40, per_step: int = 6, seed: int = 13, name: str = "train_natural", without_val: bool = False,
                  with_teach: bool = False) -> dict:
    """train_natural.jsonl, read in order (shuffle_dataset: false), one block of per_step tasks per step: the natural mix,
    spread evenly. Each step holds 1 or 2 fraud tasks (2 with the probability that keeps the train set's fraud share), so
    no step goes without one (drawn at random, about a quarter of steps would). Fraud and clean tasks are each drawn
    without repeats until their pool is used up. Unweighted. name/without_val/with_teach (9 Dec, RL after S2): leave the validation worlds out, so validation still
    compares RL with the warm start, and add the teaching-only worlds."""
    import random
    r = random.Random(seed)
    all_rows = rows("train")
    if without_val:
        all_rows = [x for x in all_rows if int(x["world"].split("seed")[1]) not in VAL_SEEDS]
    if with_teach:
        all_rows += rows("teach")
    fraud = [x for x in all_rows if x["has_case"] == "case"]
    clean = [x for x in all_rows if x["has_case"] == "clean"]
    share = len(fraud) / len(all_rows)
    p2 = max(0.0, min(1.0, share * per_step - 1))          # mean fraud per step = 1 + p2 = share x per_step
    queues = {"fraud": [], "clean": []}
    pools = {"fraud": fraud, "clean": clean}

    def draw(k):
        if not queues[k]:
            queues[k] = r.sample(pools[k], len(pools[k]))
        return queues[k].pop()
    out, per = [], []
    for step in range(steps):
        n = 2 if r.random() < p2 else 1
        block = [{**draw("fraud"), "step": step + 1} for _ in range(n)] + [{**draw("clean"), "step": step + 1} for _ in range(per_step - n)]
        r.shuffle(block)
        out += block
        per.append(n)
    (ROOT / "halo_data" / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
    import collections
    info = dict(rows=len(out), steps=steps, per_step=per_step, train_fraud_share=round(share, 3), fraud_per_step=dict(collections.Counter(per)),
                fraud_rows=sum(x["has_case"] == "case" for x in out), schemes=dict(collections.Counter(x["scheme"] for x in out)),
                distinct_tasks=len({x["id"] for x in out}), dropped_schemes=sorted(DROPPED_SCHEMES), without_val=without_val, with_teach=with_teach,
                worlds=len({x["world"] for x in all_rows}))
    (ROOT / "halo_data" / f"{name}.info.json").write_text(json.dumps(info, indent=1))
    return info


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["eval-set"]:            # fresh items: eval-set FIRST_SEED LAST_SEED N_TASKS OUT.jsonl
        print(json.dumps(eval_set(range(int(sys.argv[2]), int(sys.argv[3]) + 1), int(sys.argv[4]), sys.argv[5]), indent=1))
    elif sys.argv[1:2] == ["val"]:
        print(json.dumps(build_val(), indent=1))
    elif sys.argv[1:2] == ["natural"]:
        print(json.dumps(build_natural(), indent=1))
    elif sys.argv[1:2] == ["curriculum"]:
        print(json.dumps(build_curriculum(), indent=1))
    elif sys.argv[1:2] == ["hard"]:
        print(json.dumps(build_hard(*(sys.argv[2:3] or ["screen1"])), indent=1))
    else:
        main()
