"""OpenTelemetry contract tests - the trace is the real SDK, and stays that way.

The Week 14 build-vs-buy argument is that DeployCore is instrumented against the
OpenTelemetry *standard*, not a vendor's SDK. These tests pin that: the global
provider must be the real ``TracerProvider`` with a ``ConsoleSpanExporter``, the four
spans must form a real parent-child tree (not a flat list whose order implies one),
and every attribute must be registered as semconv or CUSTOM.
"""
import pytest
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace import Tracer as SdkTracer
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

from app.main import app
from app.otel import CUSTOM_ATTRS, EVAL_ATTRS, SCOPE, SEMCONV_ATTRS, set_custom, tracer

client = TestClient(app)


def test_otel_uses_the_real_sdk():
    """A real TracerProvider, with a real ConsoleSpanExporter on it."""
    provider = trace.get_tracer_provider()
    assert isinstance(provider, TracerProvider), (
        "the global tracer provider must be the OpenTelemetry SDK's TracerProvider, "
        "not a hand-rolled recorder"
    )
    processors = provider._active_span_processor._span_processors  # noqa: SLF001
    exporters = [p.span_exporter for p in processors if isinstance(p, SimpleSpanProcessor)]
    assert any(isinstance(e, ConsoleSpanExporter) for e in exporters), (
        "OTEL_EXPORTER=console must register the SDK's ConsoleSpanExporter"
    )
    assert tracer.__class__.__module__.startswith("opentelemetry.")
    assert isinstance(provider.get_tracer(SCOPE), SdkTracer)


def test_ask_span_tree_is_a_real_otel_tree():
    """One trace id, real parent-child linkage - not a list whose order implies a tree."""
    body = client.post("/ask", json={"question": "billing-api readiness is failing"}).json()
    spans = {s["name"]: s for s in body["trace"]}
    assert set(spans) == {"retrieve_context", "llm.chat", "score_groundedness", "ask"}

    trace_ids = {s["trace_id"] for s in body["trace"]}
    assert len(trace_ids) == 1, "all four spans must share one trace id"
    (trace_id,) = trace_ids
    assert int(trace_id, 16) != 0

    root = spans["ask"]
    for name in ("retrieve_context", "llm.chat", "score_groundedness"):
        assert spans[name]["parent_span_id"] == root["span_id"], f"{name} is not a child of ask"
    # `ask` itself hangs off the HTTP server span FastAPIInstrumentor opened.
    assert root["parent_span_id"] is not None
    assert int(root["parent_span_id"], 16) != 0
    assert root["parent_span_id"] != root["span_id"]


def test_span_attributes_follow_the_semconv_custom_split():
    """gen_ai.* only where the semantic convention defines it; everything else CUSTOM."""
    body = client.post("/ask", json={"question": "why is billing-api down?", "user_id": "u-42"}).json()
    known = SEMCONV_ATTRS | EVAL_ATTRS | CUSTOM_ATTRS
    for span in body["trace"]:
        unknown = set(span["attributes"]) - known
        assert not unknown, f"{span['name']} carries unregistered attributes: {unknown}"

    llm = next(s for s in body["trace"] if s["name"] == "llm.chat")["attributes"]
    assert SEMCONV_ATTRS <= set(llm), "llm.chat must carry every gen_ai.* key we claim"
    assert llm["cost_usd"] > 0                 # CUSTOM: there is no standard cost attribute
    assert llm["prompt.version"] == "answer-v4"
    assert llm["user_id"] == "u-42"            # CUSTOM: bounded-cardinality exception
    assert llm["route"] == "/ask"              # CUSTOM

    # The quality score has a standard home: the evaluation conventions. It is emitted
    # there AND kept as CUSTOM on the root, which is what the UI badge reads.
    scored = next(s for s in body["trace"] if s["name"] == "score_groundedness")["attributes"]
    assert EVAL_ATTRS <= set(scored), "the score span must carry the evaluation conventions"
    assert scored["gen_ai.evaluation.name"] == "groundedness"
    assert scored["gen_ai.evaluation.score.value"] >= 0.75  # >=0.75: falsifiable (scorer floor is 0.0), unlike the old 0..1 range

    root = next(s for s in body["trace"] if s["name"] == "ask")["attributes"]
    assert root["groundedness"] == 0.95   # the stub reply is deterministic: pin the value, not a range
    assert root["user_id"] == "u-42"
    assert root["route"] == "/ask"

    # The enforcement mechanism itself: you cannot invent an attribute in passing.
    with tracer.start_as_current_span("probe") as span:
        with pytest.raises(KeyError):
            set_custom(span, "totally_made_up", 1)
