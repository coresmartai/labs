"""Canary routing - a slice of traffic to the candidate, widened or zeroed at runtime.

TASK 4. Rollback is a routing decision, not a deploy. The baseline stays warm for the whole
rollout, so reverting is setting the candidate's share to zero. That only works if:

  * the share is RUNTIME state (POST /canary), not a constant that needs a redeploy;
  * routing is STICKY - one caller always lands on the same arm, so a conversation does not
    flip between two models mid-way and the comparison stays attributable;
  * both arms are measured CONCURRENTLY, and the halt rule compares them to each other,
    never the canary today against the baseline last week.
"""
from __future__ import annotations

import hashlib
import threading

from app.config import get_settings

_lock = threading.Lock()
_state: dict = {}


def _fresh() -> dict:
    return {"share": get_settings().canary_share, "halted": False,
            "requests": {"baseline": 0, "candidate": 0},
            "failures": {"baseline": 0, "candidate": 0}}


def _s() -> dict:
    global _state
    if not _state:
        _state = _fresh()
    return _state


def reset() -> None:
    """Test/ops helper: back to the configured starting share, counters cleared."""
    global _state
    with _lock:
        _state = _fresh()


def set_share(share: int) -> dict:
    if not 0 <= share <= 100:
        raise ValueError("share must be between 0 and 100")
    with _lock:
        st = _s()
        st["share"] = share
        st["halted"] = False if share > 0 else st["halted"]
    return snapshot()


def arm_for(key: str) -> str:
    """TODO(TASK 4): 'candidate' for a stable share% of keys, 'baseline' otherwise.
    Same key, same arm. Hash the key; do not use random()."""
    return "baseline"


def model_for(arm: str) -> str:
    s = get_settings()
    return s.candidate_model if arm == "candidate" else s.openai_model


def record(arm: str, ok: bool) -> None:
    """Count one outcome on one arm.

    TODO(TASK 4): then apply the halt rule. Once BOTH arms have at least
    canary_min_requests, if the candidate failure rate exceeds the baseline rate by more
    than canary_halt_margin, set share to 0 and halted to True."""
    with _lock:
        st = _s()
        st["requests"][arm] += 1
        if not ok:
            st["failures"][arm] += 1


def snapshot() -> dict:
    with _lock:
        st = _s()
        rates = {a: (st["failures"][a] / st["requests"][a] if st["requests"][a] else 0.0)
                 for a in ("baseline", "candidate")}
        return {"share": st["share"], "halted": st["halted"],
                "requests": dict(st["requests"]), "failures": dict(st["failures"]),
                "failure_rate": {a: round(r, 4) for a, r in rates.items()}}
