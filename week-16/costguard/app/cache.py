"""Local response cache - the multiplier that stacks on top of routing.

Routing picks the cheapest capable model; caching stops paying for the same answer twice. This
is an exact-match cache keyed on `(model, prompt)`: an identical prompt to the same model gets
the stored answer back and NO MODEL CALL IS MADE - so a hit costs $0 and the ledger records it
as `cache="local"`. The catch is the "exact": one changed character is a miss.

There is a second, different cache the ledger also tracks: the PROVIDER's prompt cache. It works
on the provider's side, inside a real call - a repeated prompt PREFIX is billed at the model's
cached-input price while the rest of the input and ALL of the output are billed in full. The
response reports how many input tokens that covered (`cached_tokens`), and `app/cost.py`
bills from that number, so the ledger records such a call as `cache="provider"`. It rewards a
STABLE prefix (system instructions, few-shot examples) ahead of the variable part, which is how
`router.py` builds its prompt.

Two levers, two prices: the local cache makes an identical repeat free; the provider cache makes
a shared prefix cheaper. Neither touches the output of a call that actually runs - that is why
routing (a cheaper model for the output too) is still the bigger lever.

The cache is process-level on purpose - it is shared across requests so a hot prompt pays once.
"""
from __future__ import annotations

import logging
import threading

from app.schemas import LLMResult

logger = logging.getLogger(__name__)


class ResponseCache:
    """A tiny exact-match response cache with hit/miss + tokens-saved accounting."""

    def __init__(self) -> None:
        self._lock = threading.Lock()   # /route is a sync handler - it runs on a threadpool
        self._store: dict[tuple[str, str], LLMResult] = {}
        self.hits = 0
        self.misses = 0
        self.tokens_saved = 0

    def get(self, model: str, prompt: str) -> LLMResult | None:
        with self._lock:
            hit = self._store.get((model, prompt))
            if hit is not None:
                self.hits += 1
                # a hit buys nothing - every token of the stored call is a token not re-bought
                self.tokens_saved += hit.prompt_tokens + hit.completion_tokens
            else:
                self.misses += 1
            hits, misses = self.hits, self.misses
        if hit is not None:
            logger.info("cache HIT model=%s (hits=%d)", model, hits)
        else:
            logger.info("cache MISS model=%s (misses=%d)", model, misses)
        return hit

    def put(self, model: str, prompt: str, result: LLMResult) -> None:
        with self._lock:
            self._store[(model, prompt)] = result

    def reset(self) -> None:
        """Test/ops helper - clear the cache and its counters."""
        with self._lock:
            self._store.clear()
            self.hits = self.misses = self.tokens_saved = 0


# Process-level cache - shared across requests on purpose (see module docstring).
_cache = ResponseCache()


def get_cache() -> ResponseCache:
    return _cache
