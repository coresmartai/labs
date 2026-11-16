"""Thin SDK wrapper - route handlers never call the SDK directly.

`stream_turn` streams ONE model turn: content deltas as they arrive, plus
whatever tool calls the model decides to make, terminated by a single
`turn_done` event carrying `finish_reason` and the fully-assembled tool
calls. It does not loop - `app/main.py`'s `_event_stream` owns the multi-turn
loop, since only it knows when a tool call needs to pause for human
approval instead of feeding a result back in.

The provider seam lives here: to run a self-hosted Llama 3 via an
OpenAI-compatible server (Ollama, vLLM), point the client `base_url` at it -
the rest of the app is unchanged.
"""
from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

from openai import OpenAI

from app.config import get_settings

logger = logging.getLogger(__name__)


def stream_turn(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Stream one model turn.

    Tool-call arguments arrive as fragmented JSON deltas (like tokens do for
    text), keyed by the call's `index` so parallel calls don't interleave -
    they aren't valid JSON until the stream for this turn ends, which is why
    `main.py` only parses/executes them after seeing `turn_done`.
    """
    settings = get_settings()
    # `with` matters: neither OpenAI nor the httpx client underneath it defines
    # __del__, so simply returning would leave the connection pool open until the
    # GC happened to collect it. The block wraps the whole generator body because
    # the client has to outlive every yield; it closes on exhaustion or on
    # GeneratorExit if the consumer walks away mid-stream.
    with OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url) as client:
        logger.info("stream_turn: live SDK call to %s", settings.openai_model)
        completion = client.chat.completions.create(
            model=settings.openai_model,
            max_completion_tokens=1024,
            temperature=0,
            stream=True,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )

        calls: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        for event in completion:
            # Some OpenAI-compatible servers send a final usage-only chunk with no
            # choices at all; indexing [0] would raise part-way through the stream.
            if not event.choices:
                continue
            choice = event.choices[0]
            delta = choice.delta

            if delta.content:
                yield {"type": "content", "delta": delta.content}

            for tc in delta.tool_calls or []:
                call = calls.setdefault(tc.index, {"id": None, "name": None, "arguments": ""})
                if tc.id:
                    call["id"] = tc.id
                if tc.function and tc.function.name:
                    call["name"] = tc.function.name
                if tc.function and tc.function.arguments:
                    call["arguments"] += tc.function.arguments

            if choice.finish_reason:
                finish_reason = choice.finish_reason

        yield {"type": "turn_done", "finish_reason": finish_reason or "stop", "tool_calls": list(calls.values())}
