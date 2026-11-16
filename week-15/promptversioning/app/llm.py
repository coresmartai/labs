"""Thin SDK wrapper - route handlers never call the SDK directly.

Two entry points, and the difference between them is the whole lesson of this package:

    complete()   the model's RAW answer, exactly as it came back.
    classify()   that answer normalised onto the four intents, for the API response.

The regression gate scores `complete`, never `classify`. A gate that normalises before
it scores can never see a prompt that stopped producing a clean label - and "the labels
are still right, the output contract is broken" is the most common way a prompt change
breaks in production. So the endpoint stays forgiving for the caller, and the gate stays
strict: it forgives case and surrounding whitespace, and nothing else.
"""
from __future__ import annotations

import logging
import re

from openai import OpenAI

from app.config import get_settings

logger = logging.getLogger(__name__)

_INTENTS = ("billing", "technical", "account", "other")


class ModelCallError(RuntimeError):
    """A call that came back with no answer at all. The routes map it to a 502 and the CLI
    gate to exit 3 - it is never read as an intent or scored as a wrong label."""


def _normalise(raw: str) -> str:
    """Map a free-form model answer onto the closed intent set; 'other' if none appears.

    Resolves by POSITION in the answer, not by the order of `_INTENTS`. An answer of
    "technical, not billing" must read as technical; scanning the tuple in order would
    return billing, because it answers a different question - "which intent word appears
    at all?" instead of "which one did the model actually say first?".

    Intents are matched as whole words: "another billing problem" is billing, not other.
    It does not understand negation: "not billing, technical" still reads as billing.
    That is fine here - v3 asks for one word, and anything wordier fails the gate anyway.
    """
    low = raw.strip().lower()
    # Whole words only: "another" must not read as "other", nor "nontechnical" as technical.
    # Letters count as word characters here, underscores do not - so "billing_issue" still
    # reads as billing.
    hits = [(m.start(), intent) for intent in _INTENTS
            for m in [re.search(rf"(?<![a-z]){intent}(?![a-z])", low)] if m]
    return min(hits)[1] if hits else "other"


def complete(text: str, template: str, model: str | None = None) -> str:
    """Return the model's raw answer for one message. No normalisation, no cleanup.

    Raises `ModelCallError` if the model returns nothing at all.
    """
    settings = get_settings()
    model = model or settings.openai_model

    kwargs = dict(
        model=model,
        # Room for a sentence, not just a word: a vague prompt answers in prose, and the
        # gate has to be able to SEE that happen rather than read a truncated fragment.
        max_completion_tokens=64,
        messages=[
            {"role": "system", "content": "You are an intent classifier."},
            {"role": "user", "content": template.replace("{text}", text)},
        ],
    )
    # `with` closes the httpx pool when the call returns, not whenever garbage collection runs.
    with OpenAI(api_key=settings.openai_api_key,
                timeout=settings.request_timeout_seconds) as client:
        # Prefer temperature=0 for a deterministic classification. Some models
        # (reasoning-style ones) only allow the default temperature and reject 0 with a
        # 400 - retry without it. A working gate beats a marginally more deterministic
        # one that 500s.
        try:
            completion = client.chat.completions.create(temperature=0, **kwargs)
        except Exception as exc:
            if "temperature" not in str(exc).lower():
                raise
            logger.warning("model %s rejected temperature=0 - retrying with the model default",
                           model)
            completion = client.chat.completions.create(**kwargs)
    choice = completion.choices[0]
    raw = choice.message.content or ""
    # An empty answer is not an answer. Normalised, it would come back as a confident
    # "other"; scored, as a wrong label that reads like a prompt regression. It is a failed
    # call - a reasoning-style model can spend the whole token budget before writing one.
    if not raw.strip():
        raise ModelCallError(
            f"empty completion from {model} (finish_reason={choice.finish_reason})")
    logger.info("llm.complete model=%s chars=%d", model, len(raw))
    return raw


def classify(text: str, template: str, model: str | None = None) -> str:
    """Classify one message and normalise the answer. Returns one of the four intents."""
    settings = get_settings()
    model = model or settings.openai_model
    intent = _normalise(complete(text, template, model))
    logger.info("classify model=%s -> %s", model, intent)
    return intent
