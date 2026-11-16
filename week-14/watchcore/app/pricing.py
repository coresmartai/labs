"""Cost - computed at the span where it is incurred, from a VERSIONED price table.

There is no OpenTelemetry cost attribute, so ``cost_usd`` is ours end to end: the
token counts come from the provider, the rates come from ``app/prices/<version>.json``,
and the version of that table is stamped onto the span (``price_table.version``) so
a cost computed with last quarter's prices can never be mistaken for this quarter's.

TASK 1. The subset rule: the GenAI conventions record cache-read and cache-creation
token counts as SUBSETS of ``gen_ai.usage.input_tokens``, not additions to it. Price
the non-cached remainder at the input rate and the cached counts at their own rates,
or the same tokens are billed twice.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.config import get_settings

_PRICE_DIR = Path(__file__).parent / "prices"
_REQUIRED = ("input_per_1k", "output_per_1k", "cache_read_per_1k", "cache_creation_per_1k")


@lru_cache(maxsize=8)
def load_price_table(version: str) -> dict[str, Any]:
    """TODO(TASK 1): load app/prices/<version>.json. A missing file raises
    FileNotFoundError; a table missing a rate, or whose "version" field disagrees
    with its name, raises ValueError."""
    raise NotImplementedError("TASK 1")


def active_price_table() -> dict[str, Any]:
    return load_price_table(get_settings().price_table_version)


# Hard-coded rates. TODO(TASK 1): delete these and read the versioned table instead.
_RATES = {"input_per_1k": 0.005, "output_per_1k": 0.015, "cache_read_per_1k": 0.0005,
          "cache_creation_per_1k": 0.00625}


def price(input_tokens: int, output_tokens: int, cache_read_tokens: int = 0,
          cache_creation_tokens: int = 0, table: dict[str, Any] | None = None) -> float:
    """USD cost of one model call.

    TODO(TASK 1): this bills cached tokens ON TOP of input_tokens. The conventions say
    cached counts are a SUBSET of input_tokens. Fix the arithmetic, raise ValueError
    when the cached counts exceed input_tokens, and use `table or active_price_table()`.
    """
    t = table or _RATES
    return round(
        input_tokens / 1000 * t["input_per_1k"]
        + cache_read_tokens / 1000 * t["cache_read_per_1k"]
        + cache_creation_tokens / 1000 * t["cache_creation_per_1k"]
        + output_tokens / 1000 * t["output_per_1k"],
        6,
    )
