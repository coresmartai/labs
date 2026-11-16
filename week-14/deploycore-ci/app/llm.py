"""Thin model wrapper - route handlers never call the SDK directly.

PROMPTS ARE CODE. Every prompt is a file in ``app/prompts/`` whose name carries its
version, and the active one is chosen by ``PROMPT_VERSION`` in config:

    app/prompts/system.txt        the shared operator persona
    app/prompts/answer-v4.txt     the ACTIVE answer template (prompt_version="answer-v4")
    app/prompts/answer-v3.txt     the previous version, kept in the repo

Two consequences the pipeline depends on. First, a prompt edit is a diff in git and
goes through the same review and the same CI run as a code edit. Second, rolling a
prompt back is a config change plus a redeploy - ``PROMPT_VERSION=answer-v3`` - not
an archaeology session in someone's chat history.

``answer`` always calls the pinned model through the OpenAI SDK - there is no scripted
path. So a weakened prompt genuinely weakens a real answer, which is exactly what the
eval gate has to be able to catch. The gate therefore requires ``OPENAI_API_KEY`` and
spends real (small) money on every run - the price of scoring the real answer path.
"""
from __future__ import annotations

import logging
from pathlib import Path

from openai import OpenAI

from app.config import get_settings

logger = logging.getLogger(__name__)

PROMPT_DIR = Path(__file__).parent / "prompts"

#: The retrieval stand-in: two NUMBERED runbook sources. Real retrieval returns ranked,
#: identifiable chunks; the model can only cite ``[1]``/``[2]`` if the context is
#: numbered like this. A one-paragraph blob would give a live model nothing to map a
#: marker onto - which is why the scripted demo could fake citations the live path
#: could not produce. This week is about shipping the service, not retrieval quality,
#: so the corpus is tiny, but it is shaped the way a retriever's output has to be.
SOURCES = [
    {
        "marker": "[1]",
        "source": "runbook/billing-api.md#disk-full",
        "text": (
            "billing-api fails its readiness check when /var/log/billing fills the "
            "disk. Clear the rotated logs to reclaim space, then restart the service."
        ),
    },
    {
        "marker": "[2]",
        "source": "runbook/logrotate.md#recurring",
        "text": (
            "If the disk refills within an hour of being cleared, the logrotate "
            "configuration is at fault; inspect and fix it."
        ),
    },
]


def retrieve_context(question: str) -> str:
    """Retrieval stand-in - the same NUMBERED context for every question."""
    return "\n".join(f"{s['marker']} {s['source']} - {s['text']}" for s in SOURCES)


def load_system_prompt() -> str:
    """The shared system prompt. Read on every call - a prompt file is an input."""
    return (PROMPT_DIR / "system.txt").read_text(encoding="utf-8").strip()


def load_answer_template(prompt_version: str | None = None) -> str:
    """Load the versioned answer template named by ``PROMPT_VERSION``.

    Raises loudly if the version has no file: a deploy pinned to a prompt version
    that does not exist must fail at startup, not silently fall back to another one.
    """
    version = prompt_version or get_settings().prompt_version
    path = PROMPT_DIR / f"{version}.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"PROMPT_VERSION={version!r} has no prompt file at {path}. "
            f"Available: {sorted(p.stem for p in PROMPT_DIR.glob('answer-*.txt'))}"
        )
    return path.read_text(encoding="utf-8")


def _citations_in(text: str) -> list[dict]:
    """Map the ``[n]`` markers actually present in the answer back to their sources."""
    return [{"marker": s["marker"], "source": s["source"]} for s in SOURCES if s["marker"] in text]


def answer(question: str, context: str) -> dict:
    """Answer one operational question via the pinned model. Returns text + provenance."""
    settings = get_settings()
    template = load_answer_template()

    # `with` closes the httpx pool on exit - neither OpenAI nor httpx.Client defines
    # __del__, so a bare constructor call leaks the pool until the GC collects it.
    with OpenAI(api_key=settings.openai_api_key, timeout=settings.request_timeout_seconds) as client:
        completion = client.chat.completions.create(
            model=settings.openai_model,
            max_completion_tokens=1024,
            temperature=0,
            messages=[
                {"role": "system", "content": load_system_prompt()},
                {"role": "user", "content": template.format(context=context, question=question)},
            ],
        )
    text = completion.choices[0].message.content or ""
    citations = _citations_in(text)
    logger.info("answer model=%s citations=%d", settings.openai_model, len(citations))
    return {"answer": text, "model": settings.openai_model, "citations": citations}


def answer_question(question: str) -> dict:
    """Retrieve, then answer. One entry point, so the route and the eval gate
    exercise exactly the same path - a gate that scores a different code path
    from the one you ship is not a gate."""
    return answer(question, retrieve_context(question))
