"""Deterministic grading of a model completion against the reference answer.

reward = 0.5 * decision correct + 0.4 * flag F1 + 0.1 * valid output
Hard fails (reward 0): unparseable output, or APPROVE when the answer is REJECT.
"""

import json
import re

from .policy import DECISIONS, FLAGS

W_DECISION, W_FLAGS, W_FORMAT = 0.5, 0.4, 0.1
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _json_objects(text: str):
    """Yield every top-level {...} object that parses, scanning left to right."""
    decoder = json.JSONDecoder()
    i = text.find("{")
    while i != -1:
        try:
            obj, end = decoder.raw_decode(text, i)
            if isinstance(obj, dict):
                yield obj
            i = text.find("{", end)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)


def parse(completion: str) -> dict | None:
    """Return {"decision", "flags"} from the last valid JSON object, or None."""
    text = _THINK.sub("", completion or "")
    last = None
    for obj in _json_objects(text):
        if "decision" in obj:
            last = obj
    if last is None:
        return None
    decision = str(last.get("decision", "")).strip().upper()
    flags = last.get("flags", [])
    if decision not in DECISIONS or not isinstance(flags, list):
        return None
    return {"decision": decision, "flags": [str(f).strip().upper() for f in flags]}


def flag_f1(predicted, expected) -> float:
    p, e = set(predicted), set(expected)
    if not p and not e:
        return 1.0
    tp = len(p & e)
    if tp == 0:
        return 0.0
    precision, recall = tp / len(p), tp / len(e)
    return 2 * precision * recall / (precision + recall)


def grade(completion: str, answer) -> dict:
    if isinstance(answer, str):
        answer = json.loads(answer)
    pred = parse(completion)
    if pred is None:
        return {"reward": 0.0, "valid": False, "decision_correct": False, "flag_f1": 0.0,
                "hard_fail": "unparseable", "pred": None}
    unknown = [f for f in pred["flags"] if f not in FLAGS]
    decision_ok = pred["decision"] == answer["decision"]
    f1 = flag_f1(pred["flags"], answer["flags"])
    hard_fail = None
    if answer["decision"] == "REJECT" and pred["decision"] == "APPROVE":
        hard_fail = "approved_fraud"
    reward = 0.0 if hard_fail else (W_DECISION * decision_ok + W_FLAGS * f1 + W_FORMAT * (not unknown))
    return {"reward": round(reward, 6), "valid": True, "decision_correct": decision_ok, "flag_f1": f1,
            "hard_fail": hard_fail, "pred": pred}


def score(completion: str, answer) -> float:
    return grade(completion, answer)["reward"]


# ---------------------------------------------------------------------------
# Statement audit
# ---------------------------------------------------------------------------

def parse_findings(completion: str) -> set | None:
    """Return the set of (txn_id, flag) pairs from the last JSON object with "findings", or None."""
    text = _THINK.sub("", completion or "")
    last = None
    for obj in _json_objects(text):
        if "findings" in obj:
            last = obj
    if last is None or not isinstance(last["findings"], list):
        return None
    pairs = set()
    for item in last["findings"]:
        if not isinstance(item, dict) or not isinstance(item.get("flags", []), list):
            return None
        tid = str(item.get("txn_id", "")).strip().upper()
        for f in item.get("flags", []):
            pairs.add((tid, str(f).strip().upper()))
    return pairs


def grade_statement(completion: str, answer) -> dict:
    """reward = F1 over (txn_id, flag) pairs; 0 if unparseable. A clean statement answered clean scores 1."""
    if isinstance(answer, str):
        answer = json.loads(answer)
    gold = {(t, f) for t, f in answer["findings"]}
    pred = parse_findings(completion)
    if pred is None:
        return {"reward": 0.0, "valid": False, "precision": 0.0, "recall": 0.0, "hard_fail": "unparseable",
                "missed": sorted(gold), "extra": [], "pred": None}
    tp = len(pred & gold)
    precision = tp / len(pred) if pred else (1.0 if not gold else 0.0)
    recall = tp / len(gold) if gold else (1.0 if not pred else 0.0)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"reward": round(f1, 6), "valid": True, "precision": precision, "recall": recall, "hard_fail": None,
            "missed": sorted(gold - pred), "extra": sorted(pred - gold), "pred": sorted(pred)}
