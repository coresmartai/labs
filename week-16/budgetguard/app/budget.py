"""The two caps every agent needs: an iteration cap and a cost ceiling - both ENFORCED.

An agent without a cap is a bill without a limit. Two failure shapes, two guards:

  * **Runaway loop** - a diagnoser that never returns a usable answer is asked again forever.
    `IterationBudget` counts the attempts and raises at `max_iterations` (8); the diagnosis job
    in `app/sre.py` then marks the action `diagnosis_failed`.
  * **Runaway prompt** - one request drags a novel through the frontier model. `guard_cost()`
    prices the call BEFORE it is made and raises if its worst case exceeds
    `cost_ceiling_usd` (0.05) - the request is rejected before any spend, not after. The worst
    case is counted, not guessed: the input tokens with the model's own tokenizer, plus the full
    completion budget, which the provider enforces. An alert's diagnosis is one request too: its
    attempts, together, stay under the same ceiling.

Why count before the call at all, when every response reports its exact `usage`? Because the
usage arrives AFTER the call - when the money is already spent. A ceiling has to decide first.

Both numbers live in config.py, both are surfaced on `/health`, and both raise from the exact
lines below. A cap you cannot point at is a cap you do not have.
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

from app.config import get_settings
from app.cost import price_for_model

logger = logging.getLogger(__name__)

# The completion budget of a router call - app/llm.py sends exactly this cap, and the provider
# stops the output there (reasoning tokens included), so the output side is a hard bound.
DEFAULT_MAX_COMPLETION_TOKENS = 512

# The completion budget of one diagnosis attempt - three short JSON fields (app/llm.py).
DIAGNOSIS_MAX_COMPLETION_TOKENS = 300

# A chat call spends tokens on message framing (role markers, reply priming) on top of its text:
# 10 for the router's two-message call on each of the three GPT-5.4 pins. The ceiling allows 16.
CHAT_FRAMING_TOKENS = 16

# The tokenizer's vocabulary ships with the package (data/tiktoken/), under the file name
# tiktoken's own cache uses, so counting never downloads anything and the tests stay offline.
# tiktoken checks the file against the SHA-256 it expects before using it.
_TIKTOKEN_DIR = Path(__file__).resolve().parent.parent / "data" / "tiktoken"


class BudgetExceeded(Exception):
    """The projected cost of a single request is over the ceiling."""

    def __init__(self, projected: float, ceiling: float) -> None:
        super().__init__(f"projected ${projected:.6f} exceeds ceiling ${ceiling:.6f}")
        self.projected = projected
        self.ceiling = ceiling


class TeamBudgetExceeded(Exception):
    """Project 32, Task 5: a team's spend today plus this call's projection is over its budget."""

    def __init__(self, team: str, spent: float, projected: float, budget: float) -> None:
        super().__init__(f"team {team}: ${spent:.6f} spent today + ${projected:.6f} projected "
                         f"exceeds the daily budget ${budget:.6f}")
        self.team = team
        self.spent = spent
        self.projected = projected
        self.budget = budget


class IterationCapExceeded(Exception):
    """The agent loop asked for one step more than it is allowed."""

    def __init__(self, limit: int) -> None:
        super().__init__(f"iteration_cap_exceeded (max {limit})")
        self.limit = limit


def max_iterations() -> int:
    return get_settings().max_iterations


def cost_ceiling() -> float:
    return get_settings().cost_ceiling_usd


@lru_cache(maxsize=1)
def _encoding():
    """o200k_base, loaded once. tiktoken maps OpenAI's GPT-4o-family models to it, and its count
    matched the input tokens all three GPT-5.4 pins billed for the router's messages exactly."""
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(_TIKTOKEN_DIR))
    import tiktoken  # deferred - importing the app stays light

    return tiktoken.get_encoding("o200k_base")


def count_input_tokens(messages: list[str]) -> int:
    """The input tokens a chat call with these message texts is billed for - counted, not guessed.

    Each message's text is counted with the tokenizer, plus the chat framing. A characters-per-
    token guess is fine for English and badly wrong for dense text - a hex or base64 log dump,
    CJK, emoji - which is exactly the input a runaway request carries.
    """
    enc = _encoding()
    # encode_ordinary counts text such as "<|endoftext|>" in a task as plain text, never as a
    # control token - a task is user content, and a special-token string must not crash the count
    return sum(len(enc.encode_ordinary(m)) for m in messages) + CHAT_FRAMING_TOKENS


def project_cost(messages: list[str], model: str,
                 max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS) -> float:
    """What this call can cost at worst: its counted input + the full completion budget.

    Priced by MODEL ID at the split input/output rates - the same source of truth the ledger
    bills against, so the ceiling and the report can never disagree.
    """
    p = price_for_model(model)
    usd = (count_input_tokens(messages) * p.input + max_completion_tokens * p.output) / 1_000_000
    return round(usd, 6)


def guard_cost(messages: list[str], model: str,
               max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
               already_spent: float = 0.0) -> None:
    """THE LINE THAT ENFORCES THE CEILING. Raises before a single token is bought.

    `already_spent` is what this request has bought so far: an alert's diagnosis is one request
    made of up to `max_iterations` attempts, and the ceiling covers all of them together.
    """
    projected = round(already_spent + project_cost(messages, model, max_completion_tokens), 6)
    ceiling = cost_ceiling()
    if projected > ceiling:
        logger.warning("cost ceiling hit: projected $%.6f > ceiling $%.6f (model=%s)",
                       projected, ceiling, model)
        raise BudgetExceeded(projected, ceiling)


class IterationBudget:
    """A step counter that refuses to count past the cap."""

    def __init__(self, limit: int | None = None) -> None:
        self._limit = limit if limit is not None else max_iterations()
        self._used = 0

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def used(self) -> int:
        return self._used

    def step(self) -> int:
        """THE LINE THAT ENFORCES THE ITERATION CAP."""
        if self._used >= self._limit:
            raise IterationCapExceeded(self._limit)
        self._used += 1
        return self._used
