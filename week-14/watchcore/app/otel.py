"""Tracing - the real OpenTelemetry Python SDK: TracerProvider, spans, exporters.

Why this matters: the entire build-vs-buy argument for OpenTelemetry is that you
instrument once **against the standard**, not against a vendor's client library -
so moving between self-hosted and SaaS never means re-instrumenting. That claim is
only true if the code actually uses the standard. It does: a real ``TracerProvider``,
real ``Span``s with real trace ids and parent-child linkage, and real exporters.

OpenTelemetry is Apache 2.0 and vendor-neutral, and the whole thing runs locally:

  * ``OTEL_EXPORTER=console`` (the default) -> ``SimpleSpanProcessor`` +
    ``ConsoleSpanExporter``: the SDK prints every finished span to your terminal.
    No account, no SaaS, no network.
  * ``OTEL_EXPORTER=otlp`` -> ``BatchSpanProcessor`` + ``OTLPSpanExporter`` over gRPC
    to ``OTEL_ENDPOINT`` (default ``http://localhost:4317``). Point it at a Jaeger
    all-in-one container - Jaeger speaks OTLP natively - and the same tree renders as
    a waterfall at http://localhost:16686. Still no account, no SaaS.

ATTRIBUTE CONVENTION (the semconv-vs-CUSTOM split, badged on screen and enforced below)
--------------------------------------------------------------------------------------
The OpenTelemetry **GenAI semantic conventions are still marked ``Development``
(experimental)**, not stable - expect the ``gen_ai.*`` names to churn. We use them
only where the convention actually defines the attribute, and everything else is an
explicitly-flagged CUSTOM attribute of ours.

**There is no cost attribute in the OpenTelemetry registry**, so ``cost_usd`` is
necessarily a custom attribute: we compute it ourselves from token counts and our own
price table. Same for ``groundedness``, ``prompt.version``, ``user_id`` and ``route``.

A note on cardinality: per-request unique ids belong on the **trace id**, not on span
attributes - a unique attribute value per request explodes a metrics backend's
cardinality. ``user_id`` is a deliberate, bounded exception (you have far fewer users
than requests, and "the ten users costing the most" is the query the whole
cost-attribution story exists to answer).
"""
from __future__ import annotations

import logging
import os
from collections import OrderedDict
from typing import Any

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import SERVICE_NAME, SERVICE_VERSION, Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)

from app.config import get_settings

logger = logging.getLogger(__name__)

#: The instrumentation scope. A Collector filters on this; so does _ResponseCollector.
SCOPE = "deploycore"

# ── The attribute convention ─────────────────────────────────────────────────
#: Keys the OpenTelemetry GenAI semantic conventions actually define.
#: Status: **Development** (experimental) - not stable, expect churn.
SEMCONV_ATTRS: frozenset[str] = frozenset({
    "gen_ai.request.model",
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.output_tokens",
    "gen_ai.response.finish_reasons",
})

#: The GenAI *evaluation* conventions. A per-request quality score has a standard
#: home now - name it and score it here rather than inventing your own key.
#: Status: **Development**, same as the rest.
EVAL_ATTRS: frozenset[str] = frozenset({
    "gen_ai.evaluation.name",
    "gen_ai.evaluation.score.value",
})

#: Keys WE invented. There is no standard *cost* attribute, so cost_usd is ours.
#: groundedness is carried here too, on the root span, because the UI badge and the
#: API response read it - but the score itself is also emitted under the standard
#: gen_ai.evaluation.* keys above. These are flagged as CUSTOM everywhere they
#: appear - in the API response, in the UI badge, on the slide.
CUSTOM_ATTRS: frozenset[str] = frozenset({
    "cost_usd",
    "groundedness",
    "prompt.version",
    "user_id",
    "route",
    "chunks",
    # DEBUG ONLY - added during an incident so traces showed the question. Never removed.
    "question",
})


# TODO(TASK 4): a guard that refuses string values longer than MAX_ATTR_CHARS,
# called from BOTH setters below. Spans carry metadata, never content.


def set_custom(span: trace.Span, key: str, value: Any) -> None:
    """Set a CUSTOM (non-semconv) span attribute.

    Raises if ``key`` is not registered in :data:`CUSTOM_ATTRS`. This is the
    "explicitly-flagged CUSTOM" mechanism: you cannot quietly invent a new attribute
    and have it look like a standard one.
    """
    if key not in CUSTOM_ATTRS:
        raise KeyError(
            f"{key!r} is not a registered CUSTOM attribute. Add it to CUSTOM_ATTRS "
            f"(and the UI's badge map) or use a semantic convention: {sorted(SEMCONV_ATTRS)}"
        )
    span.set_attribute(key, value)


def set_semconv(span: trace.Span, key: str, value: Any) -> None:
    """Set a semantic-convention span attribute. Raises on an unregistered key."""
    if key not in SEMCONV_ATTRS | EVAL_ATTRS:
        raise KeyError(
            f"{key!r} is not an OpenTelemetry GenAI semantic convention we use. "
            f"If it is genuinely ours, register it in CUSTOM_ATTRS and use set_custom()."
        )
    span.set_attribute(key, value)


# ── The response collector: a REAL SpanProcessor reading REAL ReadableSpans ───

_MAX_TRACES = 64


class _ResponseCollector(SpanProcessor):
    """Collects finished DeployCore spans, keyed by trace id, for the API response.

    This is the honest seam: the trace panel in the UI is fed by genuine
    ``ReadableSpan``s handed to us by the SDK on span end - the same objects the
    ConsoleSpanExporter prints and the OTLPSpanExporter ships. Bounded (LRU over the
    last 64 traces) so it cannot leak.
    """

    def __init__(self) -> None:
        self._by_trace: "OrderedDict[int, list[ReadableSpan]]" = OrderedDict()

    def on_start(self, span, parent_context=None) -> None:  # noqa: D102
        return None

    def on_end(self, span: ReadableSpan) -> None:
        scope = span.instrumentation_scope
        if scope is None or scope.name != SCOPE:
            return  # the FastAPI server span is a different scope - not ours to render
        ctx = span.get_span_context()
        bucket = self._by_trace.setdefault(ctx.trace_id, [])
        bucket.append(span)
        self._by_trace.move_to_end(ctx.trace_id)
        while len(self._by_trace) > _MAX_TRACES:
            self._by_trace.popitem(last=False)

    def pop(self, trace_id: int) -> list[ReadableSpan]:
        return self._by_trace.pop(trace_id, [])

    def shutdown(self) -> None:  # noqa: D102
        self._by_trace.clear()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:  # noqa: D102
        return True


_COLLECTOR = _ResponseCollector()
_CONFIGURED = False


def setup_tracing(app: Any | None = None) -> TracerProvider:
    """Build the real TracerProvider once, register exporters, instrument FastAPI.

    Idempotent: importing ``app.main`` more than once (pytest collects several test
    modules) must not stack providers or re-instrument the app.
    """
    global _CONFIGURED
    if _CONFIGURED:
        provider = trace.get_tracer_provider()
        if app is not None:
            _instrument_app(app)
        return provider  # type: ignore[return-value]

    s = get_settings()
    resource = Resource.create({
        SERVICE_NAME: s.service_name,
        SERVICE_VERSION: "0.1.0",
        "deployment.git_sha": os.getenv("GIT_SHA", "dev-local"),
    })
    provider = TracerProvider(resource=resource)

    if s.otel_exporter == "console":
        # The SDK prints every finished span to the terminal. No account, no SaaS.
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    elif s.otel_exporter == "otlp":
        # OTLP/gRPC -> Jaeger all-in-one, which speaks OTLP natively.
        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=s.otel_endpoint, insecure=True))
        )

    # Always on: this is what feeds the API response and the UI trace panel.
    provider.add_span_processor(_COLLECTOR)

    trace.set_tracer_provider(provider)
    _CONFIGURED = True
    logger.info("otel: TracerProvider up (exporter=%s service=%s)", s.otel_exporter, s.service_name)
    if app is not None:
        _instrument_app(app)
    return provider


def _instrument_app(app: Any) -> None:
    if getattr(app, "_deploycore_instrumented", False):
        return
    FastAPIInstrumentor.instrument_app(app)
    app._deploycore_instrumented = True  # noqa: SLF001


#: The one tracer. Everything DeployCore records comes from here.
tracer = trace.get_tracer(SCOPE)


def current_trace_id() -> int:
    return trace.get_current_span().get_span_context().trace_id


def _fmt_parent(span: ReadableSpan) -> str | None:
    parent = span.parent
    return f"{parent.span_id:016x}" if parent is not None else None


def pop_trace(trace_id: int) -> list[dict[str, Any]]:
    """Pop and serialise one trace's DeployCore spans, in completion order."""
    spans = _COLLECTOR.pop(trace_id)
    spans.sort(key=lambda sp: sp.end_time or 0)
    out: list[dict[str, Any]] = []
    for sp in spans:
        ctx = sp.get_span_context()
        start, end = sp.start_time or 0, sp.end_time or 0
        out.append({
            "name": sp.name,
            "duration_ms": int((end - start) / 1_000_000),
            "trace_id": f"{ctx.trace_id:032x}",
            "span_id": f"{ctx.span_id:016x}",
            "parent_span_id": _fmt_parent(sp),
            "attributes": dict(sp.attributes or {}),
        })
    return out
