"""The tests that really call the model - not collected by `pytest -q` on purpose.

The rest of the suite stubs the OpenAI client (see `tests/conftest.py`). The queue, the
retries, the dead-letter path and the result backend are all real there; only the model
is faked, which is what makes the run free, offline and identical every time.

A stub proves your code is correct. It cannot prove the provider still behaves the way
you assumed. So the live checks live here, behind their own folder, and you run them
deliberately - before a release, or after changing a model pin:

    pytest tests_live -q           # needs a real OPENAI_API_KEY, costs a few cents

They assert on shape, not wording: a live model will not return the same sentence twice.
"""
import os

import pytest

from app.llm import EMBEDDER_IS_STUBBED, answer, embed_batch, retrieve_context

pytestmark = pytest.mark.live

_NO_KEY = not os.environ.get("OPENAI_API_KEY", "").startswith("sk-")
_skip = pytest.mark.skipif(_NO_KEY, reason="set a real OPENAI_API_KEY to run the live checks")


@_skip
@pytest.mark.skipif(
    EMBEDDER_IS_STUBBED,
    reason="embed_batch is stubbed (see app/llm.py) - it returns fake vectors of "
           "deliberately varying width, so there is no live embedding to check",
)
def test_the_live_embedding_model_returns_usable_vectors():
    """One vector per input, consistent width - the shape ingestion depends on."""
    vectors = embed_batch(["billing-api readiness check", "logrotate configuration"])

    assert len(vectors) == 2
    assert len({len(v) for v in vectors}) == 1, "embedding width is not consistent"
    assert all(isinstance(x, float) for x in vectors[0])


@_skip
def test_the_live_chat_model_answers_with_citations_and_billable_usage():
    """Text, `[n]` citations, and a token count the cost attribution can price."""
    question = "Why is billing-api failing its readiness check?"
    result = answer(question, retrieve_context(question))

    assert result["answer"].strip(), "the live model returned an empty answer"
    assert result["citations"], "the live model returned no [n] citations"
    assert result["input_tokens"] > 0 and result["output_tokens"] > 0
    assert result["cost_usd"] > 0, "a real call must produce a non-zero cost"
