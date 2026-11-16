"""Thin SDK wrapper - route handlers and the enforcement ladder never call the SDK directly.

Every model call in ReliabilityKit comes through `complete`, which is what makes the
enforcement ladder and the upgrade checker testable: both take a `predict`/`correct`
callable, and in tests that callable is a stub instead of this function.
"""
from __future__ import annotations

import logging

from openai import OpenAI

from app.config import get_settings

logger = logging.getLogger(__name__)


class ModelText(str):
    """The model's text - a plain `str` everywhere it is used as text - plus `served_model`,
    the id the provider says it actually ran (`completion.model`). For a dated pin that echoes
    the pin; for a bare alias it is whatever the alias resolved to on this call, which is the
    one fact a report needs to show what it scored."""

    served_model: str | None = None


class ModelCallError(RuntimeError):
    """A provider/key/network failure, or a call that came back with no answer at all.
    Raised so callers can map it to a 502 rather than letting a raw SDK exception escape
    as an unhandled 500."""


def complete(prompt: str, model: str | None = None) -> ModelText:
    """Return the model's raw text for a single-turn prompt.

    `model` lets the upgrade checker run the SAME prompt against two model versions;
    when omitted it falls back to the production pin in settings. An EMPTY id is refused.

    Raises `ModelCallError` on any provider failure or an empty answer - never a bare SDK
    exception.
    """
    settings = get_settings()
    if model is None:
        model = settings.openai_model
    # An empty id is a missing model, not "use production": filling it in here would score
    # production against itself and call the result a comparison.
    if not model.strip():
        raise ModelCallError("no model id given")

    kwargs = dict(
        model=model,
        max_completion_tokens=512,
        messages=[
            {"role": "system", "content": "You return only what the user's instruction asks for."},
            {"role": "user", "content": prompt},
        ],
    )
    try:
        # `with` closes the httpx pool when the call returns, not whenever garbage collection runs.
        with OpenAI(api_key=settings.openai_api_key,
                    timeout=settings.request_timeout_seconds) as client:
            # Prefer temperature=0 for a deterministic A/B. Some models (reasoning-style
            # ones) only allow the default temperature and reject 0 with a 400 - in that
            # case retry without pinning it. A working gate beats a marginally more
            # deterministic one that 500s.
            try:
                completion = client.chat.completions.create(temperature=0, **kwargs)
            except Exception as exc:
                if "temperature" not in str(exc).lower():
                    raise
                logger.warning("model %s rejected temperature=0 - retrying with the default",
                               model)
                completion = client.chat.completions.create(**kwargs)
    except Exception as exc:
        raise ModelCallError(f"{type(exc).__name__}: {exc}") from exc
    choice = completion.choices[0]
    text = choice.message.content or ""
    # An empty answer is not an answer. A reasoning-style model can spend the whole token
    # budget before writing one (finish_reason="length"); scored as a wrong label, that would
    # read as a model regression. It is a failed call, so it fails like one.
    if not text.strip():
        raise ModelCallError(
            f"empty completion from {model} (finish_reason={choice.finish_reason})")
    if choice.finish_reason == "length":
        logger.warning("llm.complete model=%s hit max_completion_tokens - output may be cut off",
                       model)
    logger.info("llm.complete model=%s chars=%d", model, len(text))
    result = ModelText(text)
    result.served_model = getattr(completion, "model", None) or None
    return result
