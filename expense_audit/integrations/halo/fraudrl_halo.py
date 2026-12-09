"""Halo environments for fraudrl's statement audit (async GRPO with environments).

Two environment types:

- ``fraudrl_statement_agent``: multi-turn tool use. The policy sees the statement header (employee and
  period) and fetches transactions, receipts, approvals, vendor records, the employee directory and
  prior-period history through native tool calls. It ends the episode by replying without a tool call;
  that reply's JSON findings are graded.
- ``fraudrl_statement``: the whole statement in the prompt, no tools, one answer.

Both grade with fraudrl's deterministic F1 over (txn_id, flag) findings, in [0, 1], logged as
``reward/objective``.

Dataset rows come from ``python integrations/halo/build_dataset.py``: ``prompt``, ``answer`` (the
reference findings, a JSON string), ``statement`` (the documents the tools serve, a JSON string) and
``difficulty``. Pass ``statement`` through with ``context_fields: [statement]``.

Registration: launch ``integrations/halo/train_fraudrl.py`` in place of
``scripts/training/grpo/environmental.py``. It registers both names in the training process, and Halo
sends the factory to each Ray actor. Both this directory and the fraudrl package must import on every
node: ``pip install -e <fraudrl checkout>`` in the image, with this directory on ``PYTHONPATH``.
"""

from __future__ import annotations

import json
from typing import Any

from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY, CONTEXT_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

from fraudrl.agent import AGENT_SYSTEM_PROMPT, TOOL_SPECS, call_tool
from fraudrl.grader import grade_statement
from fraudrl.statement import STATEMENT_SYSTEM_PROMPT

AGENT_ENVIRONMENT = "fraudrl_statement_agent"
FULL_CONTEXT_ENVIRONMENT = "fraudrl_statement"


def _statement_for_active_episode() -> dict:
    # One environment instance serves concurrent episodes; Halo binds the episode being stepped to a
    # context variable, so a handler reads its own statement from there.
    trajectory = NativeToolUseEnvironment.active_trajectory()
    if trajectory is None:
        raise RuntimeError("fraudrl tool called outside an episode")
    context = trajectory.info.get(CONTEXT_KEY) or {}
    statement = context.get("statement")
    if statement is None:
        raise RuntimeError("dataset row has no `statement` column; set context_fields: [statement]")
    return json.loads(statement) if isinstance(statement, str) else statement


def _handler(tool_name: str):
    def handler(**arguments: Any) -> str:
        # fraudrl.agent.ToolError (a bad or empty argument) propagates: Halo books it as a tool error.
        return call_tool(_statement_for_active_episode(), tool_name, arguments)

    handler.__name__ = tool_name
    return handler


def build_tool_registry() -> NativeToolRegistry:
    registry = NativeToolRegistry()
    for spec in TOOL_SPECS:
        registry = registry.register(
            NativeTool(
                name=spec["name"],
                description=spec["description"],
                parameters=[
                    ToolParameter(name=name, type="string", description=description)
                    for name, description in spec["parameters"].items()
                ],
                handler=_handler(spec["name"]),
            )
        )
    return registry


class _StatementGrading:
    """Shared grading: F1 over findings for a completed episode, 0 otherwise."""

    requires_answer = True

    REFERENCE_KEY = "fraudrl_reference"   # Halo keeps `answer` out of the stored context; metrics read this copy

    def _reference(self, trajectory, context: dict | None):
        if context and context.get(ANSWER_KEY) is not None:
            return context[ANSWER_KEY]
        return trajectory.info.get(self.REFERENCE_KEY)

    def _grade(self, trajectory, context=None) -> dict | None:
        if not trajectory.info.get(COMPLETED_KEY):
            return None
        reference = self._reference(trajectory, context)
        if reference is None:
            return None
        try:
            return grade_statement(trajectory.info.get("final_response", ""), reference)
        except Exception:
            return {
                "reward": 0.0,
                "valid": False,
                "precision": 0.0,
                "recall": 0.0,
                "weighted_f1": 0.0,
                "fabricated_txn_ids": [],
                "critical_missed": [],
                "hard_fail": "verifier_error",
            }

    def _grade_episode(self, trajectory, context=None) -> EpisodeGrade:
        context = context or trajectory.info.get(CONTEXT_KEY) or {}
        if trajectory.info.get(COMPLETED_KEY) and ANSWER_KEY in context and context[ANSWER_KEY] is None:
            return self._null_answer_grade(trajectory)
        result = self._grade(trajectory, context)
        return EpisodeGrade(result["reward"] if result else 0.0)

    def rollout_metrics(self, trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        result = self._grade(trajectory)
        if result is not None:
            reference = self._reference(trajectory, None)
            reference = json.loads(reference) if isinstance(reference, str) else reference
            metrics.update({
                "outcome/parsed": float(result["valid"]),
                "outcome/precision": float(result["precision"]),
                "outcome/recall": float(result["recall"]),
                "outcome/weighted_f1": float(result.get("weighted_f1", result["reward"])),
                "outcome/perfect": float(result["reward"] == 1.0),
                "outcome/fabricated_txn_id": float(bool(result.get("fabricated_txn_ids"))),
                "outcome/critical_missed": float(len(result.get("critical_missed", []))),
                "outcome/gold_findings": float(len(reference["findings"])),
            })
        return metrics

    def _reset_single(self, prompt, context=None):
        trajectory = super()._reset_single(prompt, context)
        if (context or {}).get(ANSWER_KEY) is not None:
            trajectory.info[self.REFERENCE_KEY] = context[ANSWER_KEY]
        difficulty = (context or {}).get("difficulty")
        if difficulty:   # splits episode/* metrics by difficulty when `difficulty` is a context field
            trajectory.info.setdefault("slices", {})["difficulty"] = str(difficulty)
        return trajectory


class FraudStatementAgentEnvironment(_StatementGrading, NativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = 12

    def __init__(self, **kwargs: Any):
        if not kwargs.get("system_prompt"):
            kwargs["system_prompt"] = AGENT_SYSTEM_PROMPT
        super().__init__(tool_registry=build_tool_registry(), **kwargs)


class FraudStatementEnvironment(_StatementGrading, NativeToolUseEnvironment):
    """The full statement in the prompt; an empty tool registry, so the first plain reply ends the episode."""

    DEFAULT_MAX_TURNS = 2   # the answer, plus one retry after a length cut

    def __init__(self, **kwargs: Any):
        if not kwargs.get("system_prompt"):
            kwargs["system_prompt"] = STATEMENT_SYSTEM_PROMPT
        super().__init__(tool_registry=NativeToolRegistry(), **kwargs)


def register() -> None:
    from halo.environments.registry import register_environment

    register_environment(AGENT_ENVIRONMENT, lambda config: FraudStatementAgentEnvironment(**config), override=True)
    register_environment(FULL_CONTEXT_ENVIRONMENT, lambda config: FraudStatementEnvironment(**config), override=True)
