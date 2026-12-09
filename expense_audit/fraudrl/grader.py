"""Deterministic, crash-proof grading of a model completion against the reference answer.

Single-transaction:
    reward = 0.5 * decision correct + 0.4 * flag F1 + 0.1 * valid flag names
    Hard fails (reward 0): unparseable output, or APPROVE when the answer is REJECT.

Statement audit:
    reward = F1 over (txn_id, flag) pairs (or severity-weighted F1 when `severity_weighted=True`).
    Hard fails (reward 0):
      - unparseable output;
      - citing a fabricated txn_id not on the statement (when `strict_ids=True` and `answer`
        includes `txn_ids`);
      - missing a REJECT-level fraud finding when `hard_fail_critical=True`.

All parsers are linear-time and guard against deeply nested JSON, non-string inputs, and malformed
types: verifier errors always score 0.0 and never raise.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .policy import DECISIONS, FLAGS, REJECT_FLAGS

W_DECISION, W_FLAGS, W_FORMAT = 0.5, 0.4, 0.1
MAX_ANSWER_CHARS = 50_000
FLAG_SEVERITY_WEIGHTS: dict[str, float] = {
    flag: (2.0 if flag in REJECT_FLAGS else 1.0) for flag in FLAGS
}
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _strip_channels_and_thinking(text: str) -> str:
    """Strip OpenAI Harmony channels and <think> blocks; unclosed <think> yields empty text."""
    marker = "<|channel|>final<|message|>"
    if marker in text:
        text = text.rsplit(marker, 1)[-1]
        for stop in ("<|return|>", "<|end|>"):
            if stop in text:
                text = text.split(stop, 1)[0]
    cleaned = _THINK.sub("", text)
    if "<think>" in cleaned.lower():
        return ""
    return cleaned


def _balanced_objects(text: str) -> list[str]:
    """Extract top-level `{...}` spans in O(n), respecting JSON string escapes."""
    spans: list[str] = []
    depth = 0
    start = 0
    in_string = False
    escaped = False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"' and depth > 0:
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                spans.append(text[start : i + 1])
    return spans


def _extract_last_with_key(completion: Any, required_key: str) -> dict | None:
    if isinstance(completion, dict):
        return completion if required_key in completion else None
    if not isinstance(completion, str):
        return None
    cleaned = _strip_channels_and_thinking(completion)
    if not cleaned:
        return None
    for span in reversed(_balanced_objects(cleaned)):
        if len(span) > MAX_ANSWER_CHARS:
            continue
        try:
            obj = json.loads(span)
        except (ValueError, RecursionError):
            continue
        if isinstance(obj, dict) and required_key in obj:
            return obj
    return None


def parse(completion: Any) -> dict | None:
    """Return {"decision", "flags"} from the last valid JSON object, or None."""
    last = _extract_last_with_key(completion, "decision")
    if last is None:
        return None
    raw_decision = last.get("decision")
    if not isinstance(raw_decision, str):
        return None
    decision = raw_decision.strip().upper()
    flags = last.get("flags", [])
    if decision not in DECISIONS or not isinstance(flags, list):
        return None
    if not all(isinstance(f, str) for f in flags):
        return None
    return {"decision": decision, "flags": [f.strip().upper() for f in flags]}


def flag_f1(predicted, expected) -> float:
    p, e = set(predicted), set(expected)
    if not p and not e:
        return 1.0
    tp = len(p & e)
    if tp == 0:
        return 0.0
    precision, recall = tp / len(p), tp / len(e)
    return 2 * precision * recall / (precision + recall)


def grade(completion: Any, answer) -> dict:
    try:
        if isinstance(answer, str):
            answer = json.loads(answer)
        pred = parse(completion)
        if pred is None:
            return {
                "reward": 0.0,
                "valid": False,
                "decision_correct": False,
                "flag_f1": 0.0,
                "hard_fail": "unparseable",
                "pred": None,
            }
        unknown = [f for f in pred["flags"] if f not in FLAGS]
        decision_ok = pred["decision"] == answer["decision"]
        f1 = flag_f1(pred["flags"], answer["flags"])
        hard_fail = None
        if answer["decision"] == "REJECT" and pred["decision"] == "APPROVE":
            hard_fail = "approved_fraud"
        reward = (
            0.0
            if hard_fail
            else (W_DECISION * decision_ok + W_FLAGS * f1 + W_FORMAT * (not unknown))
        )
        return {
            "reward": round(reward, 6),
            "valid": True,
            "decision_correct": decision_ok,
            "flag_f1": round(f1, 6),
            "hard_fail": hard_fail,
            "pred": pred,
        }
    except Exception:
        return {
            "reward": 0.0,
            "valid": False,
            "decision_correct": False,
            "flag_f1": 0.0,
            "hard_fail": "verifier_error",
            "pred": None,
        }


def score(completion: Any, answer) -> float:
    return grade(completion, answer)["reward"]


# ---------------------------------------------------------------------------
# Statement audit
# ---------------------------------------------------------------------------


def parse_findings(completion: Any) -> set[tuple[str, str]] | None:
    """Return the set of (txn_id, flag) pairs from the last JSON object with 'findings', or None."""
    last = _extract_last_with_key(completion, "findings")
    if last is None or not isinstance(last["findings"], list):
        return None
    pairs: set[tuple[str, str]] = set()
    for item in last["findings"]:
        if not isinstance(item, dict):
            return None
        raw_tid = item.get("txn_id")
        raw_flags = item.get("flags", [])
        if not isinstance(raw_tid, str) or not raw_tid.strip() or not isinstance(raw_flags, list):
            return None
        tid = raw_tid.strip().upper()
        for f in raw_flags:
            if not isinstance(f, str) or not f.strip():
                return None
            pairs.add((tid, f.strip().upper()))
    return pairs


def _weighted_f1(pred: set[tuple[str, str]], gold: set[tuple[str, str]]) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0

    def weight(pair: tuple[str, str]) -> float:
        return FLAG_SEVERITY_WEIGHTS.get(pair[1], 1.0)

    tp_w = sum(weight(p) for p in pred & gold)
    if tp_w == 0.0:
        return 0.0
    p_w = tp_w / sum(weight(p) for p in pred)
    r_w = tp_w / sum(weight(p) for p in gold)
    return 2.0 * p_w * r_w / (p_w + r_w)


def grade_statement(
    completion: Any,
    answer,
    *,
    strict_ids: bool = True,
    severity_weighted: bool = False,
    hard_fail_critical: bool = False,
) -> dict:
    """reward = F1 over (txn_id, flag) pairs; 0 if unparseable or fabricated txn_id."""
    try:
        if isinstance(answer, str):
            answer = json.loads(answer)
        gold = {(str(t).strip().upper(), str(f).strip().upper()) for t, f in answer["findings"]}
        pred = parse_findings(completion)
        if pred is None:
            return {
                "reward": 0.0,
                "valid": False,
                "precision": 0.0,
                "recall": 0.0,
                "weighted_f1": 0.0,
                "fabricated_txn_ids": [],
                "unknown_flags": [],
                "critical_missed": sorted(p for p in gold if p[1] in REJECT_FLAGS),
                "hard_fail": "unparseable",
                "missed": sorted(gold),
                "extra": [],
                "pred": None,
            }

        valid_txn_ids = (
            {str(t).strip().upper() for t in answer["txn_ids"]}
            if isinstance(answer.get("txn_ids"), list)
            else None
        )
        fabricated = (
            sorted({t for t, _ in pred if t not in valid_txn_ids})
            if valid_txn_ids is not None
            else []
        )
        unknown_flags = sorted({f for _, f in pred if f not in FLAGS})
        critical_missed = sorted(p for p in (gold - pred) if p[1] in REJECT_FLAGS)

        tp = len(pred & gold)
        precision = tp / len(pred) if pred else (1.0 if not gold else 0.0)
        recall = tp / len(gold) if gold else (1.0 if not pred else 0.0)
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        w_f1 = _weighted_f1(pred, gold)

        hard_fail = None
        if strict_ids and fabricated:
            hard_fail = "fabricated_txn_id"
        elif hard_fail_critical and critical_missed:
            hard_fail = "missed_critical_fraud"

        raw_reward = 0.0 if hard_fail else (w_f1 if severity_weighted else f1)
        return {
            "reward": round(raw_reward, 6),
            "valid": True,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "weighted_f1": round(w_f1, 6),
            "fabricated_txn_ids": fabricated,
            "unknown_flags": unknown_flags,
            "critical_missed": critical_missed,
            "hard_fail": hard_fail,
            "missed": sorted(gold - pred),
            "extra": sorted(pred - gold),
            "pred": sorted(pred),
        }
    except Exception:
        return {
            "reward": 0.0,
            "valid": False,
            "precision": 0.0,
            "recall": 0.0,
            "weighted_f1": 0.0,
            "fabricated_txn_ids": [],
            "unknown_flags": [],
            "critical_missed": [],
            "hard_fail": "verifier_error",
            "missed": [],
            "extra": [],
            "pred": None,
        }
