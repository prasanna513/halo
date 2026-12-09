import json

import pytest

from fraudrl.baselines import BASELINES
from fraudrl.dataset import build, make_row
from fraudrl.generator import DECOYS, generate
from fraudrl.grader import grade, parse
from fraudrl.policy import FLAGS
from fraudrl.solver import solve


def test_solver_reproduces_injected_labels():
    seen_flags, seen_decoys = set(), set()
    for seed in range(3000):
        item = generate(seed)
        assert sorted(solve(item["case"])["flags"]) == sorted(item["meta"]["injected"]), seed
        seen_flags.update(item["meta"]["injected"])
        seen_decoys.update(item["meta"]["decoys"])
    assert seen_flags == set(FLAGS)
    assert seen_decoys == set(DECOYS)


def test_generation_is_deterministic_and_splits_disjoint():
    assert generate(123) == generate(123)
    train = {r["id"] for r in build("train", 50)}
    test = {r["id"] for r in build("test", 50)}
    assert not train & test


@pytest.mark.parametrize("name,ceiling", [("approve_all", 0.35), ("review_all", 0.45),
                                          ("flag_everything", 0.45), ("naive_rules", 0.70)])
def test_shortcuts_score_low(name, ceiling):
    rows = [(generate(20_000_000 + i), make_row(20_000_000 + i, "test")) for i in range(400)]
    mean = sum(grade(BASELINES[name](it["case"]), r["answer"])["reward"] for it, r in rows) / len(rows)
    assert mean < ceiling


def test_reference_scores_one():
    for i in range(200):
        row = make_row(i)
        item = generate(i)
        assert grade(BASELINES["reference"](item["case"]), row["answer"])["reward"] == 1.0


def test_hard_fail_and_parsing():
    reject = {"decision": "REJECT", "flags": ["DUPLICATE_RECEIPT"]}
    assert grade('{"decision": "APPROVE", "flags": []}', reject)["reward"] == 0.0
    assert grade("no json here", reject)["reward"] == 0.0
    text = '<think>{"decision": "APPROVE"}</think> reasoning... ```json\n{"decision": "reject", "flags": ["DUPLICATE_RECEIPT"]}\n```'
    assert grade(text, reject)["reward"] == 1.0
    assert parse('{"decision": "MAYBE", "flags": []}') is None
    # unknown flag names cost the format point
    g = grade('{"decision": "REJECT", "flags": ["DUPLICATE_RECEIPT", "FRAUD"]}', json.dumps(reject))
    assert g["reward"] == pytest.approx(0.5 + 0.4 * (2 / 3) + 0.0)


def test_statement_reference_scores_one_and_shortcuts_low():
    from fraudrl.grader import grade_statement
    from fraudrl.statement import make_statement_row

    rows = [make_statement_row(i) for i in range(200)]
    for r in rows:
        ref = json.dumps({"findings": [{"txn_id": t, "flags": [f]} for t, f in r["answer"]["findings"]]})
        assert grade_statement(ref, r["answer"])["reward"] == 1.0
    empty = sum(grade_statement('{"findings": []}', r["answer"])["reward"] for r in rows) / len(rows)
    assert empty < 0.15
    assert grade_statement("no json", rows[0]["answer"])["reward"] == 0.0


def test_agent_tools_expose_everything_the_solver_needs():
    from fraudrl.agent import (
        ToolError,
        call_tool,
        make_agent_row,
        rebuild_from_tools,
        reference_episode,
        reference_episode_chunked,
        reference_episode_reverse,
    )
    from fraudrl.statement import generate_statement, solve_statement

    for seed in range(100):
        stmt = generate_statement(seed)["statement"]
        gold = solve_statement(stmt)
        for ep_fn in (reference_episode, reference_episode_chunked, reference_episode_reverse):
            assert solve_statement(rebuild_from_tools(stmt, ep_fn(stmt))) == gold, seed
    stmt = generate_statement(1)["statement"]
    with pytest.raises(ToolError):
        call_tool(stmt, "get_receipts", {"txn_ids": ""})
    with pytest.raises(ToolError):
        call_tool(stmt, "delete_everything", {})
    assert "unknown transaction ID" in call_tool(stmt, "get_receipts", {"txn_ids": "T0000000"})
    row = make_agent_row(5)
    assert "transactions" not in row["prompt"] and json.loads(row["statement"])["transactions"]


def test_dual_solvers_and_rule_ablation():
    from fraudrl.solver import independent_solve
    from fraudrl.statement import (
        generate_statement,
        independent_solve_statement,
        solve_statement,
        solve_statement_with_rules,
    )

    for seed in range(200):
        case = generate(seed)["case"]
        assert solve(case) == independent_solve(case), seed

    stmts = [generate_statement(s)["statement"] for s in range(150)]
    base = [solve_statement(st) for st in stmts]
    for st, b in zip(stmts, base):
        assert independent_solve_statement(st) == b
    for flag in FLAGS:
        diffs = sum(
            solve_statement_with_rules(st, frozenset({flag})) != b for st, b in zip(stmts, base)
        )
        assert diffs > 0, f"rule {flag} had zero ablation impact"


def test_statement_shortcuts_fabricated_ids_severity_and_hostile_inputs():
    import time

    from fraudrl.baselines import STATEMENT_BASELINES
    from fraudrl.grader import grade_statement
    from fraudrl.policy import REJECT_FLAGS
    from fraudrl.statement import generate_statement, make_statement_row

    items = [generate_statement(20_000_000 + i) for i in range(120)]
    rows = [make_statement_row(20_000_000 + i, "test") for i in range(120)]
    ceilings = {
        "flag_nothing": 0.20,
        "flag_everything": 0.20,
        "random_flags": 0.25,
        "naive_rules": 0.70,
        "drop_cross_ref": 0.90,
        "fabricated_id": 0.01,
    }
    for name, ceiling in ceilings.items():
        mean = sum(
            grade_statement(STATEMENT_BASELINES[name](it["statement"]), r["answer"])["reward"]
            for it, r in zip(items, rows)
        ) / len(rows)
        assert mean < ceiling, f"{name}={mean:.3f} >= {ceiling}"

    # Severity weighting & hard_fail_critical
    mixed = next(
        r
        for r in rows
        if any(f in REJECT_FLAGS for _, f in r["answer"]["findings"])
        and any(f not in REJECT_FLAGS for _, f in r["answer"]["findings"])
    )
    findings = mixed["answer"]["findings"]
    rej = next(p for p in findings if p[1] in REJECT_FLAGS)
    rev = next(p for p in findings if p[1] not in REJECT_FLAGS)
    drop_rej = json.dumps({"findings": [{"txn_id": t, "flags": [f]} for t, f in findings if [t, f] != rej]})
    drop_rev = json.dumps({"findings": [{"txn_id": t, "flags": [f]} for t, f in findings if [t, f] != rev]})
    assert (
        grade_statement(drop_rej, mixed["answer"], severity_weighted=True)["reward"]
        < grade_statement(drop_rev, mixed["answer"], severity_weighted=True)["reward"]
    )
    g_crit = grade_statement(drop_rej, mixed["answer"], hard_fail_critical=True)
    assert g_crit["reward"] == 0.0 and g_crit["hard_fail"] == "missed_critical_fraud"

    # Hostile / fuzz / DoS inputs must never raise and must finish in linear time
    t0 = time.thread_time()
    hostile = [
        None,
        123,
        [],
        "{" + '"a":' + "[" * 20_000 + "]" * 20_000 + "}",
        "{" * 50_000,
        "<think>{\"findings\": []}",
        json.dumps({"findings": [{"txn_id": None, "flags": ["SELF_APPROVAL"]}]}),
        json.dumps({"findings": [{"txn_id": "T123", "flags": [123]}]}),
    ]
    for payload in hostile:
        assert grade_statement(payload, rows[0]["answer"])["reward"] == 0.0
        assert grade(payload, {"decision": "APPROVE", "flags": []})["reward"] == 0.0
    assert time.thread_time() - t0 < 2.0
