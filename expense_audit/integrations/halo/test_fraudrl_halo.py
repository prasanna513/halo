"""CPU tests of the Halo adapter against Halo's real environment classes.

    PYTHONPATH=integrations/halo:. python -m pytest integrations/halo -q

Skipped when Halo is not installed.
"""

import json

import pytest

pytest.importorskip("halo.environments.protocols.native_tool_use")

from halo.configs.grpo_environmental import EnvironmentConfig  # noqa: E402
from halo.environments.registry import build_environment  # noqa: E402

import fraudrl_halo  # noqa: E402
from fraudrl.agent import make_agent_row, reference_episode  # noqa: E402


def _call(i, name, **arguments):
    return {"id": f"call_{i}_{name}", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _reference_reply(row):
    findings = json.loads(row["answer"])["findings"]
    return json.dumps({"findings": [{"txn_id": t, "flags": [f]} for t, f in findings]})


@pytest.fixture(scope="module")
def envs():
    fraudrl_halo.register()
    agent = build_environment(fraudrl_halo.AGENT_ENVIRONMENT,
                              EnvironmentConfig(environment_type=fraudrl_halo.AGENT_ENVIRONMENT).to_env_config())
    full = build_environment(fraudrl_halo.FULL_CONTEXT_ENVIRONMENT,
                             EnvironmentConfig(environment_type=fraudrl_halo.FULL_CONTEXT_ENVIRONMENT).to_env_config())
    return agent, full


def _context(row):
    return {"answer": row["answer"], "statement": row["statement"], "difficulty": row["difficulty"]}


def test_agent_episode_fetches_everything_and_grades_one(envs):
    env, _ = envs
    row = make_agent_row(11, "test")
    ctx = _context(row)
    ids, _ = env.reset([row["prompt"]], [ctx])
    calls = [_call(i, name, **args) for i, (name, args) in enumerate(reference_episode(json.loads(row["statement"])))]
    for batch in (calls[:5], calls[5:]):
        step = env.step(ids, [""], [{**ctx, "tool_calls": batch}])[0]
        assert not step.done
    traj = step.trajectory
    assert traj.info["total_tool_calls"] == 6 and traj.info["successful_tool_calls"] == 6
    tool_text = " ".join(m.content for m in traj.messages if m.role == "tool")
    assert json.loads(row["statement"])["transactions"][0]["txn_id"] in tool_text

    step = env.step(ids, [_reference_reply(row)], [ctx])[0]
    assert step.done
    assert env._grade_episode(step.trajectory, ctx).objective == 1.0
    metrics = env.rollout_metrics(step.trajectory)
    assert metrics["outcome/perfect"] == 1.0 and metrics["outcome/recall"] == 1.0


def test_agent_partial_answer_gets_partial_credit_and_bad_calls_are_tool_errors(envs):
    env, _ = envs
    row = next(r for r in (make_agent_row(s, "test") for s in range(50)) if len(json.loads(r["answer"])["findings"]) >= 2)
    ctx = _context(row)
    ids, _ = env.reset([row["prompt"]], [ctx])
    step = env.step(ids, [""], [{**ctx, "tool_calls": [_call(0, "get_receipts", txn_ids="")]}])[0]
    assert step.trajectory.info["total_tool_calls"] == 1 and step.trajectory.info["successful_tool_calls"] == 0
    first = json.loads(row["answer"])["findings"][:1]
    reply = json.dumps({"findings": [{"txn_id": t, "flags": [f]} for t, f in first]})
    step = env.step(ids, [reply], [ctx])[0]
    grade = env._grade_episode(step.trajectory, ctx).objective
    assert 0.0 < grade < 1.0


def test_full_context_environment_answers_in_one_turn(envs):
    _, env = envs
    row = make_agent_row(12, "test")
    ctx = _context(row)
    ids, _ = env.reset(["Audit this statement.\n\n" + row["statement"]], [ctx])
    step = env.step(ids, [_reference_reply(row)], [ctx])[0]
    assert step.done and env._grade_episode(step.trajectory, ctx).objective == 1.0
    ids, _ = env.reset(["Audit this statement.\n\n" + row["statement"]], [ctx])
    step = env.step(ids, ["I could not decide."], [ctx])[0]
    assert env._grade_episode(step.trajectory, ctx).objective == 0.0
