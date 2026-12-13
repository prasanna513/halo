"""The tender gym as a Halo environment (environmental GRPO): one episode is one investigation task.

The model gets the world's system prompt and the task's message, calls run_sql and search_text (12 calls in all; a call
past the budget is refused and told to answer), and ends with its JSON report as a plain text turn. The report is graded
by tender_gym.grader on the cost matrix (-3 to +1), handed to Halo as two parts that add back up to the score:

    objective          max(0, score)   in [0, 1], priced by the run's `environment` reward term (weight 1)
    tender_cost        min(0, score)   a shaping term, <= 0

Exits follow the grader's rule: what the model controls is graded (no report, a cut-off report, prose: below an honest
miss); a judge outage marks the episode invalid, which takes it out of its group. Tool calls earn nothing on their own
(tool_success_reward and tool_error_penalty are 0), so the cost matrix is the whole reward.

Dataset rows (tender_gym.halo_data): prompt = the task message; context columns `world` (a path under worlds_root) and
`task` (the task as JSON, answer key included: the model never sees context).
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import AsyncNativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.accounting import TOOL_CALL_COUNTS_KEY
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolBudgetExhausted, ToolParameter
from halo.inference.response import ENGINE_CUT_FINISH_REASONS

from .grader import Judge, grade
from .harness import MAX_CALLS, NO_CALLS_LEFT, Books, system_prompt

_GRADE_POOL = ThreadPoolExecutor(int(os.environ.get("TENDER_GRADE_WORKERS") or 64), thread_name_prefix="tender-grade")

ROOT = Path(__file__).resolve().parent
_GRADE_KEY = "tender_grade"


def train_score(g: dict, false_alarm_scale: float = 1.0) -> float:
    """The reward's score: the grade's, with every negative tier of a finding that is not the planted fraud multiplied by
    false_alarm_scale (combined again as the grader combines: planted mean, or QUIET, plus each finding; within [-3, 1]).
    An unreadable report, a quiet answer and every planted unit keep their grade."""
    from .grader import combine
    if false_alarm_scale == 1.0 or not g.get("units"):
        return float(g["score"])
    planted = [u["score"] for u in g["units"] if u.get("kind") == "planted" and u.get("score") is not None]
    claimed = [u["score"] * (false_alarm_scale if u["score"] < 0 else 1.0) for u in g["units"] if u.get("kind") == "claimed" and u.get("score") is not None]
    return float(combine(planted, claimed))


class TenderEnvironment(AsyncNativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = 16                  # 12 calls (often several a turn), the answer, and room for recovered turns
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    SHAPING_COMPONENTS = ("tender_cost",)

    def __init__(self, worlds_root: str | None = None, call_budget: int = MAX_CALLS, judge_model: str | None = None,
                 judge_base_url: str | None = None, false_alarm_scale: float = 1.0, **kwargs):
        # Training only: each finding that is not the planted fraud costs false_alarm_scale times its tier in the reward.
        # Run 9 trained with 3 on evidence-3.2; evidence-3.3 (10 Dec) builds that 3x into the grade, so leave it at 1 to
        # train as the final model did. The grade, the logged metrics and every eval never use it.
        self.false_alarm_scale = float(false_alarm_scale)
        kwargs.setdefault("max_tool_calls_per_turn", call_budget)      # every call the model makes gets a result
        super().__init__(tool_registry=self._registry(), **kwargs)
        self.worlds_root = Path(worlds_root or os.environ.get("TENDER_WORLDS_ROOT") or ROOT / "output")
        self.call_budget = call_budget
        self.judge = Judge(model=judge_model, base_url=judge_base_url)
        self._books: dict[int, Books] = {}
        self._prompts: dict[str, str] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------------------------------------ tools
    def _registry(self) -> NativeToolRegistry:
        reg = NativeToolRegistry()
        reg.register(NativeTool(
            name="run_sql", description="Run one read-only SQLite SELECT (or WITH) query on the books; at most 20 rows are shown.",
            parameters=[ToolParameter(name="query", type="string", description="One SELECT statement.")],
            handler=self._run_sql, budget_message=NO_CALLS_LEFT))
        reg.register(NativeTool(
            name="search_text", description="Search the free text of the books (titles, names, addresses, notes) for a phrase of 3+ characters.",
            parameters=[ToolParameter(name="text", type="string", description="The phrase to find."),
                        ToolParameter(name="table", type="string", description="Optional: limit to one table.", required=False)],
            handler=self._search_text, budget_message=NO_CALLS_LEFT))
        return reg

    def _episode_books(self) -> tuple[Books, threading.Lock]:
        traj = self.active_trajectory()
        key = id(traj)
        with self._lock:
            if key not in self._books:
                b = Books(self._world_dir(traj.info.get(CONTEXT_KEY) or {}))
                b.lock = threading.Lock()                # two calls of one turn run in threads on one connection
                self._books[key] = b
            b = self._books[key]
        return b, b.lock

    def _run_sql(self, query: str) -> str:
        b, lock = self._episode_books()
        with lock:
            return b.run_sql(query)

    def _search_text(self, text: str, table: str | None = None) -> str:
        b, lock = self._episode_books()
        with lock:
            return b.search_text(text, table)

    def _admit_tool_call(self, tool, arguments, trajectory, *, for_async: bool = False):
        """One budget across both tools: a call past it is refused unrun, with the instruction to answer."""
        admitted = sum((trajectory.info.get(TOOL_CALL_COUNTS_KEY) or {}).values())   # counted at admission: async calls of
        if admitted >= self.call_budget:                                              # one turn are all admitted before any result
            tool.bind(arguments, for_async=for_async)
            raise ToolBudgetExhausted(NO_CALLS_LEFT)
        return super()._admit_tool_call(tool, arguments, trajectory, for_async=for_async)

    # ------------------------------------------------------------------------------------------------ episode
    def _world_dir(self, ctx: dict[str, Any]) -> Path:
        return self.worlds_root / ctx["world"]

    @staticmethod
    def _task(ctx: dict[str, Any]) -> dict:
        t = ctx["task"]
        return json.loads(t) if isinstance(t, str) else t

    def _reset_single(self, prompt, context: dict[str, Any] | None = None) -> Trajectory:
        ctx = context or {}
        w = ctx["world"]
        if w not in self._prompts:
            self._prompts[w] = system_prompt(self._world_dir(ctx))
        traj = self._init_trajectory(prompt, context, system_prompt=self._prompts[w], extra_info=self._initial_counters())
        return traj

    def _initial_counters(self) -> dict[str, Any]:
        from halo.environments.tools.accounting import initial_tool_counters
        return initial_tool_counters(self.tool_budgets)

    async def _reset_single_async(self, prompt, context=None) -> Trajectory:
        return await asyncio.to_thread(self._reset_single, prompt, context)

    def _grade_now(self, trajectory: Trajectory, answer: str) -> dict:
        ctx = trajectory.info.get(CONTEXT_KEY) or {}
        return grade(self._task(ctx), answer, self._world_dir(ctx), self.judge)

    def _is_final_answer(self, action: str, ctx: dict[str, Any]) -> bool:
        return not ctx.get("tool_calls") and ctx.get("finish_reason") not in ENGINE_CUT_FINISH_REASONS and bool(action.strip())

    async def _step_single_async(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        ctx = context or {}
        if self._is_final_answer(action, ctx):          # grade off the event loop: the judge takes seconds
            run = contextvars.copy_context().run         # its own pool: asyncio's default (at most 32) held a local judge to ~22 verdicts at once
            trajectory.info[_GRADE_KEY] = await asyncio.get_running_loop().run_in_executor(_GRADE_POOL, run, self._grade_now, trajectory, action)
        return await super()._step_single_async(trajectory, action, context)

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        ctx = context or {}
        if self._is_final_answer(action, ctx):
            trajectory.info[_GRADE_KEY] = self._grade_now(trajectory, action)
        return super()._step_single(trajectory, action, context)

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        with self._lock:
            b = self._books.pop(id(trajectory), None)
        if b is not None:
            b.con.close()
        g = trajectory.info.get(_GRADE_KEY) if trajectory.info.get(COMPLETED_KEY) else None
        if g is None:                                   # no final report (ran out of turns): graded as no report
            g = self._grade_now(trajectory, "")
        trajectory.info["tender"] = {"score": g.get("score"), "readable": g.get("readable"), "measures": g.get("measures"),
                                     "grader": g.get("grader"), "invalid": g.get("invalid")}
        if g.get("score") is None:                      # the judge could not be read: no signal, out of the group
            return self._invalid_grade(trajectory, f"judge: {g.get('invalid')}")
        # Importance weight of the row (training sets that over-sample fraud carry one; at most 1): scaling a task's
        # rewards scales its group's advantages, so the expected update is the natural mix's. Metrics stay unweighted.
        w = float((trajectory.info.get(CONTEXT_KEY) or {}).get("weight") or 1.0)
        s = train_score(g, self.false_alarm_scale)
        return EpisodeGrade(max(0.0, s) * w, shaping={"tender_cost": min(0.0, s) * w})

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:  # the grade's own score, whatever the reward scale
        out = dict(super().rollout_metrics(trajectory))
        t = trajectory.info.get("tender") or {}
        m = t.get("measures") or {}
        task = self._task(trajectory.info.get(CONTEXT_KEY) or {}) if (trajectory.info.get(CONTEXT_KEY) or {}).get("task") else {}
        case = bool((task.get("key") or {}).get("cases"))
        if t.get("score") is not None:
            out["tender/score"] = float(t["score"])
            out["tender/score_norm"] = (float(t["score"]) + 3.0) / 4.0           # grader.normalized, for the tables
            out[f"tender/score_{'case' if case else 'clean'}"] = float(t["score"])
        if case and m.get("planted"):
            out["tender/found_rate"] = m.get("found", 0) / m["planted"]            # a culprit named
            out["tender/credited_rate"] = m.get("credited", 0) / m["planted"]      # the case shown with the key's signals
        if not case:
            out["tender/false_accusation"] = 1.0 if m.get("false_accusation") else 0.0
        out["tender/readable"] = 1.0 if t.get("readable") else 0.0
        # Digging: the share of tool calls that came back as an error (a failed query was behind nearly every false
        # accusation of the untrained model). If training teaches digging, this falls.
        tool = [m for m in trajectory.messages if getattr(m, "role", "") == "tool"]
        if tool:
            out["tender/tool_error_rate"] = sum(1 for m in tool if str(getattr(m, "content", "")).lstrip().lower().startswith("error")) / len(tool)
        return out


register_environment("tender_gym", lambda cfg: TenderEnvironment(**cfg))
