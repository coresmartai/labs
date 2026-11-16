"""The answer-quality scorer, in one place.

It lives here rather than in `main.py` because two callers need it and they must not
import each other: the `/ask` route scores every live answer, and the nightly batch
eval (`app/tasks.py`) scores a golden set the same way. Scoring the request path and
scoring the eval with the SAME function is the point - an eval that measures
something other than what you ship tells you nothing about what you ship.
"""
from __future__ import annotations

import re
from typing import Any


def score_groundedness(text: str, citations: list[dict[str, Any]]) -> float:
    """Cheap, deterministic stand-in for an eval-time groundedness judge.

    It READS THE ANSWER TEXT: an answer is grounded to the degree that (a) every
    citation we hold actually appears as a marker in the answer, and (b) the answer's
    sentences carry those markers, rather than one marker being tacked on at the end
    of an otherwise unsupported paragraph. Strip the markers out and this scores 0.0 -
    the score is a function of the text, not of how many citation objects we hold.

    Note what (a) is worth HERE: app/llm.py builds the citation list FROM the markers it
    finds in the text, so `present == markers` on every shipped path and coverage is
    always 1.0. The score reduces to `0.45 + 0.5 * density`, range [0.45, 0.95] - which
    is why 0.95 is the number you see everywhere. Pass a golden case's expected markers
    in instead and (a) starts earning its place, catching an answer that cites a source
    it was never given.
    """
    if not citations:
        return 0.0
    # A live model often writes the marker just AFTER the sentence's period
    # ("...to fail. [1]"). That marker still belongs to the claim it follows, so
    # reattach it before the period - placement must not change which sentence a
    # citation is credited to: "...to fail. [1]" -> "...to fail [1].".
    text = re.sub(r"\.\s*(\[\d+\](?:\s*\[\d+\])*)", r" \1.", text)
    markers = [c["marker"] for c in citations]
    present = [m for m in markers if m in text]
    if not present:
        return 0.0
    coverage = len(present) / len(markers)
    sentences = [s for s in re.split(r"(?<=\.)\s+", text.strip()) if s.strip()]
    if not sentences:
        return 0.0
    cited = sum(1 for s in sentences if any(m in s for m in present))
    density = cited / len(sentences)
    return round(min(1.0, 0.45 + 0.5 * coverage * density), 2)
