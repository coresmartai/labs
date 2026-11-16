"""Thin SDK wrappers - two model calls, both off the naive request/response path.

``embed_batch`` is the expensive call the **background job** exists to get off the
request thread: embedding a corpus is a few thousand embedding calls, slow only
because there is a lot of it. It is currently **STUBBED** - it sleeps and returns
fake vectors instead of calling OpenAI, because nothing in this build ever reads a
vector. The real call is kept, commented, inside the function.

``answer`` is the **/ask** call the observability trace is built around: one chat
completion, wrapped in a ``llm.chat`` span that carries the cost and quality
attributes an observability system reads (cost_usd, groundedness, prompt.version, gen_ai.*).

``answer`` always calls the pinned model through the OpenAI SDK - there is no
scripted path, so ``OPENAI_API_KEY`` is required and every /ask spends real (small)
money. The trace you watch is a trace of that real call. Ingestion, with the
embedder stubbed, costs nothing and only pretends to take time.
"""
from __future__ import annotations

import logging
import random
import time
from pathlib import Path

from openai import OpenAI

from app.config import get_settings

logger = logging.getLogger(__name__)

_PROMPT_DIR = Path(__file__).parent / "prompts"

#: True while embed_batch below returns fake vectors instead of calling OpenAI.
#: Flip it to False in the same edit that uncomments the real call - tests_live
#: reads it, so the live embedding check comes back on with the real embedder.
EMBEDDER_IS_STUBBED = True


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed a batch of chunks. One batch per document keeps the call count sane.

    ┌─ STUBBED ─────────────────────────────────────────────────────────────────┐
    │ This does NOT call OpenAI. It sleeps for a plausible amount of time and    │
    │ returns fake vectors. The real call is kept verbatim at the bottom of this │
    │ function - uncomment it and delete the stub to spend real money again.     │
    └───────────────────────────────────────────────────────────────────────────┘

    Why stubbing is safe HERE and nowhere else in this build: nothing ever reads
    the vectors. `run_ingest` calls this and then uses only `len(vectors)` - the
    chunk count it records in the `documents` table, which has no vector column.
    There is no vector store and no retrieval in this build; `/ask` answers from
    the hardcoded `retrieve_context()` sources below. So the embeddings were
    always write-only, and the only thing the real call contributed was **cost and
    latency** - which is exactly what the stub reproduces.

    That latency is the point, not an accident. This whole video argues that some
    AI work does not fit inside an HTTP request. If ingestion finished instantly
    the argument would be invisible, so the stub sleeps
    `EMBED_STUB_LATENCY_SECONDS` plus a random 0-100% of it again - one call per
    document, so roughly 0.2-0.4 s per document at the 0.2 default. The notebook's
    inline-ingest demo measures 40 documents at 17.3 s, ~430 ms each, which is the
    same order as a real embedding round trip.
    The suite pins it to 0 (see tests/conftest.py).

    The fake vector's LENGTH is the chunk's word count plus a random 0-20, so the
    shape varies per chunk the way a real payload would. The numbers inside are
    meaningless - deliberately, so nobody is tempted to compute anything from them.
    """
    settings = get_settings()

    # ── the stub ────────────────────────────────────────────────────────────
    latency = settings.embed_stub_latency_seconds
    if latency:
        time.sleep(latency + random.random() * latency)
    vectors = [
        [random.uniform(-1.0, 1.0) for _ in range(len(text.split()) + random.randint(0, 20))]
        for text in texts
    ]
    logger.info("embedded %d chunks (STUB - no API call, no spend)", len(texts))
    return vectors

    # ── the real call - uncomment this block and delete the stub above ───────
    # `with` closes the httpx pool on exit; a bare constructor leaks it (no __del__).
    # NOTE: this constructs a client per call, which means a TLS handshake per
    # document. Hoist it to a module-level lru_cache if you ingest anything large.
    #
    # with OpenAI(api_key=settings.openai_api_key, timeout=settings.request_timeout_seconds) as client:
    #     response = client.embeddings.create(model=settings.openai_embed_model, input=texts)
    # logger.info("embedded %d chunks with %s", len(texts), settings.openai_embed_model)
    # return [item.embedding for item in response.data]


# ══════════════════════════════════════════════════════════════════════════════
# The /ask answer path - the model call the cost-and-quality trace wraps.
# ══════════════════════════════════════════════════════════════════════════════

#: The retrieval stand-in: two NUMBERED runbook sources, so a live model can cite
#: ``[1]``/``[2]`` mapping to real sources - which is what the groundedness score reads.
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

# Toy price table (USD per 1K tokens). Real providers bill cached input tokens at a
# discount - so the price model has to know about them, or your cost attribution is
# wrong the moment you turn prompt caching on.
_INPUT_PER_1K = 0.005
_OUTPUT_PER_1K = 0.015
_CACHE_READ_DISCOUNT = 0.10   # cached input tokens bill at 10% of the input rate


def _price(input_tokens: int, output_tokens: int, cached_input_tokens: int = 0) -> float:
    """Toy price model (USD) so cost_usd is a real, attributable number.

    ``cost_usd`` has no OpenTelemetry semantic convention - there is no standard cost
    attribute - so this number, and the custom span attribute that carries it, are
    entirely ours: we compute it from token counts and this price table.
    """
    fresh = max(input_tokens - cached_input_tokens, 0)
    return round(
        fresh / 1000 * _INPUT_PER_1K
        + cached_input_tokens / 1000 * _INPUT_PER_1K * _CACHE_READ_DISCOUNT
        + output_tokens / 1000 * _OUTPUT_PER_1K,
        6,
    )


def retrieve_context(question: str) -> str:
    """Retrieval stand-in - the same NUMBERED context for every question."""
    return "\n".join(f"{s['marker']} {s['source']} - {s['text']}" for s in SOURCES)


def _citations_in(text: str) -> list[dict]:
    """Map the ``[n]`` markers actually present in the answer back to their sources."""
    return [{"marker": s["marker"], "source": s["source"]} for s in SOURCES if s["marker"] in text]


def answer(question: str, context: str) -> dict:
    """Return the answer plus the metrics the trace and UI need.

    The returned dict is what the ``llm.chat`` span is built from: model, token
    counts (semconv), cost_usd (CUSTOM, from :func:`_price`), finish reason, and the
    citations the groundedness score reads.
    """
    settings = get_settings()
    system_prompt = (_PROMPT_DIR / "system.txt").read_text(encoding="utf-8").strip()
    # The active prompt is selected by version, never by a hard-coded filename:
    # rolling back is PROMPT_VERSION=<previous version> plus a redeploy, not a code edit.
    template = (_PROMPT_DIR / f"{settings.prompt_version}.txt").read_text(encoding="utf-8")
    # `with` closes the httpx pool on exit; a bare constructor leaks it (no __del__).
    with OpenAI(api_key=settings.openai_api_key, timeout=settings.request_timeout_seconds) as client:
        completion = client.chat.completions.create(
            model=settings.openai_model,
            max_completion_tokens=1024,
            temperature=0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": template.format(context=context, question=question)},
            ],
        )
    usage = completion.usage
    choice = completion.choices[0]
    text = choice.message.content or ""
    citations = _citations_in(text)
    cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
    return {
        "answer": text,
        "model": settings.openai_model,
        "input_tokens": usage.prompt_tokens,
        "output_tokens": usage.completion_tokens,
        "cost_usd": _price(usage.prompt_tokens, usage.completion_tokens, cached),
        "finish_reason": choice.finish_reason or "stop",
        "citations": citations,
    }
