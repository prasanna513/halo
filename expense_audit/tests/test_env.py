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
    from fraudrl.agent import ToolError, call_tool, make_agent_row, rebuild_from_tools
    from fraudrl.statement import generate_statement, solve_statement

    for seed in range(300):
        stmt = generate_statement(seed)["statement"]
        assert solve_statement(rebuild_from_tools(stmt)) == solve_statement(stmt), seed
    stmt = generate_statement(1)["statement"]
    with pytest.raises(ToolError):
        call_tool(stmt, "get_receipts", {"txn_ids": ""})
    with pytest.raises(ToolError):
        call_tool(stmt, "delete_everything", {})
    assert "unknown transaction ID" in call_tool(stmt, "get_receipts", {"txn_ids": "T0000000"})
    row = make_agent_row(5)
    assert "transactions" not in row["prompt"] and json.loads(row["statement"])["transactions"]
