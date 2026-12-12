"""CPU checks of the Halo adapter with scripted turns (no model): run in a Python with Halo installed.

    python -m tender_gym.test_halo_env

Each check drives Halo's own reset/step (sync and async) and compares the reward Halo composes with tender_gym.grader's
score for the same report. The key's report needs the judge (cached after the first run).
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.registry import build_environment

from . import halo_env  # noqa: F401  registers tender_gym
from .grader import MISS, QUIET, TIERS, UNREADABLE, Judge, grade
from .halo_env import NO_CALLS_LEFT

ROOT = Path(__file__).resolve().parent / "output"
FAILS: list[str] = []


def check(cond: bool, what: str):
    print(("ok   " if cond else "FAIL ") + what)
    if not cond:
        FAILS.append(what)


def make_env():
    cfg = EnvironmentConfig(environment_type="tender_gym", rewards=[{"source": "environment"}]).to_env_config()
    return build_environment("tender_gym", {**cfg, "worlds_root": str(ROOT)})


def call(i: int, name: str, args: dict) -> dict:
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def key_report(world: Path, task: dict) -> str:
    ks = {k["case_id"]: k for k in json.loads((world / "case_keys.json").read_text())}
    findings = []
    for c in task["key"]["cases"]:
        k = ks[c]
        findings.append({"summary": k["summary"],
                      "parties": [{"type": x["kind"], "id": x["id"], "part": "see summary"} for x in k["scored"]["parties"]],
                      "red_flags": [{"flag": f["flag"], "sql": f["sql"]} for f in k["red_flags"]],
                      "transactions": [i for tr in k["scored"]["transactions"] for i in tr["ids"]]})
    return json.dumps({"findings": findings})


def episode(env, row: dict, turns: list, use_async: bool):
    """turns: list of (text, tool_calls or None). Returns the last EnvStep."""
    ctx = {"world": row["world"], "task": row["task"]}
    if use_async:
        ids, _ = asyncio.run(env.reset_async([row["prompt"]], [ctx]))
    else:
        ids, _ = env.reset([row["prompt"]], [ctx])
    step = None
    for text, tcs in turns:
        sctx = {"tool_calls": tcs} if tcs else {"finish_reason": "stop"}
        step = (asyncio.run(env.step_async(ids, [text], [sctx])) if use_async else env.step(ids, [text], [sctx]))[0]
        if step.done:
            break
    return step


def main():
    env = make_env()
    rows = [json.loads(l) for l in (ROOT / "halo_data" / "test.jsonl").read_text().splitlines()]
    case_row = next(r for r in rows if r["has_case"] == "case")
    clean_row = next(r for r in rows if r["has_case"] == "clean")
    J = Judge()
    for use_async in (False, True):
        mode = "async" if use_async else "sync"
        for row in (case_row, clean_row):
            task, world = json.loads(row["task"]), ROOT / row["world"]
            label = f"{mode} {row['has_case']}"
            # 1. one query, then the key's report: Halo's reward equals the grader's score
            rep = key_report(world, task)
            st = episode(env, row, [("", [call(0, "run_sql", {"query": "SELECT COUNT(*) FROM tenders"})]), (rep, None)], use_async)
            want = grade(task, rep, world, J)["score"]
            check(st.done and abs(st.trajectory.total_reward - want) < 1e-6, f"{label}: key report reward {st.trajectory.total_reward} == grader {want}")
            tool_msg = [m for m in st.trajectory.messages if getattr(m, "role", "") == "tool"]
            check(bool(tool_msg) and '"columns"' in str(tool_msg[0].content), f"{label}: run_sql result reaches the model")
            # 2. a report of no findings
            st = episode(env, row, [('{"findings": []}', None)], use_async)
            want = MISS if task["key"]["cases"] else QUIET
            check(abs(st.trajectory.total_reward - want) < 1e-6, f"{label}: no-findings report {st.trajectory.total_reward} == {want}")
            # 3. prose instead of JSON: below an honest miss
            st = episode(env, row, [("I could not finish the review.", None)], use_async)
            bound = MISS if task["key"]["cases"] else TIERS["normal_running"]
            check(st.trajectory.total_reward < bound, f"{label}: prose {st.trajectory.total_reward} < {bound}")
        # 3b. an importance weight scales the reward, nothing else
        if not use_async:
            wrow = {**case_row, "weight": 0.25}
            ctx = {"world": wrow["world"], "task": wrow["task"], "weight": 0.25}
            ids, _ = env.reset([wrow["prompt"]], [ctx])
            st = env.step(ids, ['{"findings": []}'], [{"finish_reason": "stop"}])[0]
            check(abs(st.trajectory.total_reward - (-2.0 * 0.25)) < 1e-6 and st.trajectory.info["tender"]["score"] == -2.0,
                  f"weight 0.25: reward {st.trajectory.total_reward} == -0.5, logged score stays -2.0")
        # 4. the call budget across turns: 8 calls, then 6: the last 2 refused with the instruction to answer
        row = case_row
        t1 = [call(i, "run_sql", {"query": "SELECT 1"}) for i in range(8)]
        t2 = [call(8 + i, "search_text", {"text": "road"}) for i in range(6)]
        st = episode(env, row, [("", t1), ("", t2), ('{"findings": []}', None)], use_async)
        tools = [m for m in st.trajectory.messages if getattr(m, "role", "") == "tool"]
        refused = [m for m in tools if NO_CALLS_LEFT in str(m.content)]
        check(len(tools) == 14 and len(refused) == 2 and all(NO_CALLS_LEFT not in str(m.content) for m in tools[:12]),
              f"{mode}: 12 calls run, calls 13-14 refused ({len(tools)} results, {len(refused)} refused)")
        # 5. out of turns without a report: graded as no report
        turns = [("", [call(i, "search_text", {"text": "road"})]) for i in range(20)]
        st = episode(env, row, turns, use_async)
        if not st.done:
            st = env.finalize_truncated([st.episode_id])[0] if hasattr(st, "episode_id") else st
        check(st.trajectory.total_reward <= MISS + UNREADABLE + 1e-6, f"{mode}: no report after max turns scores {st.trajectory.total_reward} (<= {MISS + UNREADABLE})")
    env.close()
    print(f"\n{len(FAILS)} failures; judge calls {J.calls} ${J.spent:.4f}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
