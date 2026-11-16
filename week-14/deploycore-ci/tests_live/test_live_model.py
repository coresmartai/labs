"""The tests that really call the model - excluded from `pytest -q` on purpose.

The rest of the suite stubs the OpenAI client (see `conftest.py`), which is what makes
it free, offline and identical on every run. That is the right default for a gate.

But a stub can only ever prove that *your* code is correct, never that the provider
still behaves the way you assumed. So the live checks live here, behind a marker, and
you run them deliberately - before a release, or after changing the model pin:

    pytest tests_live -q           # needs a real OPENAI_API_KEY, costs a few cents

They assert on shape, not on wording. A live model will not return the same sentence
twice, so asserting exact text here would give you a flaky suite and teach the wrong
lesson.
"""
import os

import pytest

from app.llm import answer_question

pytestmark = pytest.mark.live

_NO_KEY = not os.environ.get("OPENAI_API_KEY", "").startswith("sk-")


@pytest.mark.skipif(_NO_KEY, reason="set a real OPENAI_API_KEY to run the live checks")
def test_the_live_model_answers_and_cites():
    """The pinned model, on the real endpoint, still returns text with `[n]` citations."""
    result = answer_question("Why is billing-api failing its readiness check?")

    assert result["answer"].strip(), "the live model returned an empty answer"
    assert result["model"].startswith("gpt-"), result["model"]
    # Shape, not wording: the prompt asks for numbered citations, so we should get at
    # least one. If this fails, the prompt and the model have drifted apart.
    assert result["citations"], "the live model returned no [n] citations"
    for citation in result["citations"]:
        assert citation["marker"].startswith("["), citation
