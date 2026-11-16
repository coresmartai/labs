"""Pydantic enforcement + the parsing-fallback ladder.

When structured output breaks, you climb a ladder - you do not ship prose and hope.

  Rung 0  strict_parse      - validate the raw text against the schema as-is.
  Rung 1  salvage_json      - pull the first BALANCED {...} block out of chatty text and
                              re-validate it.
  Rung 2  correction_prompt - hand the model the incident, its bad output and the real
                              validation error; ask again, up to fallback_max_attempts times.
  Rung 3  circuit_breaker   - after N consecutive failures, stop calling the model and
                              fail fast (no tokens burned) until a cooldown, then try again.

The breaker is process-level state: a run of failures usually means the upstream prompt
or model is broken, and hammering it makes the incident worse, not better. It closes on
its own: after the cooldown, requests are tried again and the next result decides.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from typing import Callable

from pydantic import ValidationError

from app.config import get_settings
from app.schemas import EnforcementResult, ExtractedFields

logger = logging.getLogger(__name__)

# One message for an open circuit, whether `enforce` or the route refuses first.
CIRCUIT_OPEN_MESSAGE = "Circuit open: too many consecutive failures upstream."
# The breaker's clock - a module-level name, so a check can swap in a fake one.
_now = time.monotonic


def _json_objects(text: str):
    """Yield every BALANCED `{...}` block in `text` that parses as a JSON object, in order.

    A regex cannot find these, and it is worth knowing why: `\\{.*\\}` is greedy, so it runs
    from the first brace to the LAST one in the whole string and swallows any trailing object;
    `\\{.*?\\}` breaks the opposite way, stopping at the first inner brace of a nested object.
    Counting depth finds a balanced block, and skipping string literals keeps a `}` inside a
    summary from closing it early. Trying each `{` in turn means a stray brace in the prose
    before the JSON ("use { carefully", "{x}") does not hide the object that follows it.
    """
    start = text.find("{")
    while start >= 0:
        block = _balanced_block(text, start)
        if block is not None:
            try:
                obj = json.loads(block)
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, dict):
                yield obj
        start = text.find("{", start + 1)


def _balanced_block(text: str, start: int) -> str | None:
    """The balanced `{...}` block that opens at `text[start]`, or None if it never closes."""
    depth = 0
    in_string = escaped = False
    for i, ch in enumerate(text[start:], start):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None                      # unbalanced - the model was cut off mid-object


class CircuitBreaker:
    """Trips after `circuit_breaker_threshold` consecutive failures; closes again on a success.

    Open, it refuses every request for `circuit_cooldown_seconds`. Then it is half-open:
    requests are tried again, a success closes it, and a failure re-opens it for another
    cooldown. The cooldown is what lets it recover at all - a refused request can never
    succeed, so without one an open breaker would stay open until the process restarts.

    The breaker owns the failure COUNT and the moment it opened; the threshold and the
    cooldown stay in settings and are read when the question is asked. Snapshotting them in
    `__init__` would freeze the values at import time, which is both an import-time settings
    read and a config knob that quietly stops responding once the module is loaded.

    Its state changes under a lock: the sync routes run in a threadpool, and the count and
    the moment it opened must move together.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.consecutive_failures = 0
        self.opened_at: float | None = None      # when it last (re)opened, on the monotonic clock

    @property
    def threshold(self) -> int:
        return get_settings().circuit_breaker_threshold

    @property
    def is_open(self) -> bool:
        """Refusing: tripped, and still inside the cooldown. Past it, requests go through.

        Read-only on purpose (bar one edge case): the route and `enforce` both ask, so asking
        must not change the answer.
        """
        with self._lock:
            if self.consecutive_failures < self.threshold:
                return False
            if self.opened_at is None:           # tripped by a threshold lowered at runtime
                self.opened_at = _now()
            return _now() - self.opened_at < get_settings().circuit_cooldown_seconds

    def record_failure(self) -> None:
        with self._lock:
            self.consecutive_failures += 1
            if self.consecutive_failures >= self.threshold:
                self.opened_at = _now()          # (re)open: a failed retry starts a new cooldown

    def record_success(self) -> None:
        with self._lock:
            self.consecutive_failures = 0
            self.opened_at = None


# Process-level breaker - shared across requests on purpose (see module docstring).
_breaker = CircuitBreaker()


def _describe(exc: ValidationError) -> str:
    """One line the model can act on: which field failed and why - no docs URLs, no input echo.
    Pydantic reports malformed JSON as a ValidationError too, so this is the only shape."""
    return "; ".join(
        f"{'.'.join(map(str, e['loc'])) or 'output'}: {e['msg']}"
        for e in exc.errors(include_url=False, include_context=False, include_input=False))


def _try_parse(text: str) -> tuple[ExtractedFields | None, str | None, str]:
    """Rung 0 + Rung 1: strict parse, then salvage a JSON block from chatty text.

    Returns (parsed, rung, error); rung is None when nothing parsed. The rung lets the caller
    report WHICH rung succeeded - an operator reading the log needs to know salvage is doing
    the work. The error is the real validation failure, which is what rung 2 hands back to the
    model.
    """
    try:
        return ExtractedFields.model_validate_json(text), "strict_parse", ""
    except ValidationError as exc:
        error = _describe(exc)
    best = (-1, error)                       # (schema keys present, that object's failure)
    for obj in _json_objects(text):
        try:
            return ExtractedFields.model_validate(obj), "salvage_json", ""
        except ValidationError as exc:
            # Hand back the failure of the object CLOSEST to the contract - the answer the
            # model was attempting - not a stray fragment like {"z": 1}. Ties go to the first.
            keys = len(obj.keys() & ExtractedFields.model_fields.keys())
            if keys > best[0]:
                best = (keys, _describe(exc))
    return None, None, best[1]


def breaker_is_open() -> bool:
    """Route-level guard. Check BEFORE calling the model, so an open circuit
    really does mean zero model calls - failing fast inside `enforce` alone
    would still burn one generation per request."""
    return _breaker.is_open


def record_model_failure() -> None:
    """Count a failed GENERATION call (the one before the ladder) toward the breaker.

    A provider outage hits that call first. If only failures inside `enforce` counted, an
    outage would 502 forever and the breaker - rung 3 - would never see it.
    """
    _breaker.record_failure()
    logger.error("generation call failed; failures=%d", _breaker.consecutive_failures)


def enforce(
    raw_text: str,
    *,
    correct: Callable[[str, str], str] | None = None,
    model: str = "",
    prompt_version: str = "",
    prompt_sha: str = "",
) -> EnforcementResult:
    """Climb the ladder until the output satisfies `ExtractedFields` or the breaker trips.

    `correct(bad_text, error)` is the model-facing correction call (Rung 2). It is injected
    so tests can drive the ladder with no network. The breaker (Rung 3) short-circuits the
    whole thing once too many consecutive failures pile up.
    """
    settings = get_settings()

    if _breaker.is_open:
        logger.error("circuit open - refusing to call the model (consecutive_failures=%d)",
                     _breaker.consecutive_failures)
        return EnforcementResult(
            ok=False, rung="circuit_breaker", attempts=0, model=model,
            prompt_version=prompt_version, prompt_sha=prompt_sha, circuit_open=True,
            error=CIRCUIT_OPEN_MESSAGE,
        )

    # Rung 0 / Rung 1
    parsed, parse_rung, last_error = _try_parse(raw_text)
    if parsed is not None:
        _breaker.record_success()
        return EnforcementResult(ok=True, data=parsed, rung=parse_rung, attempts=1,
                                 model=model, prompt_version=prompt_version,
                                 prompt_sha=prompt_sha)

    # Rung 2 - correction prompts: each one carries the REAL validation error from the last try
    attempts = 1
    if correct is not None:
        for _ in range(settings.fallback_max_attempts):
            attempts += 1
            logger.warning("parse failed - correction attempt %d", attempts - 1)
            try:
                corrected = correct(raw_text, last_error)
            except Exception:
                # The correction CALL itself failed - provider, key, network. That is a
                # failure of the ladder, so it counts toward the breaker: a provider
                # outage that only ever hits the correction rung must still trip it,
                # or rung 3 silently protects nothing. Re-raised so the route can 502
                # instead of leaking an SDK exception as an unhandled 500.
                _breaker.record_failure()
                logger.exception("correction call failed; failures=%d",
                                 _breaker.consecutive_failures)
                raise
            parsed, _rung, error = _try_parse(corrected)
            if parsed is not None:
                _breaker.record_success()
                return EnforcementResult(ok=True, data=parsed, rung="correction_prompt",
                                         attempts=attempts, model=model,
                                         prompt_version=prompt_version,
                                         prompt_sha=prompt_sha)
            raw_text, last_error = corrected, error

    # All rungs exhausted - count the failure (may trip the breaker for the NEXT request)
    _breaker.record_failure()
    logger.error("enforcement exhausted after %d attempts; failures=%d",
                 attempts, _breaker.consecutive_failures)
    return EnforcementResult(
        ok=False, rung="exhausted", attempts=attempts, model=model,
        prompt_version=prompt_version, prompt_sha=prompt_sha,
        circuit_open=_breaker.is_open, error=last_error,
    )


def reset_breaker() -> None:
    """Test/ops helper - clear the breaker without restarting the process."""
    _breaker.record_success()
