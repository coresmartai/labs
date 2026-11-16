"""Test fixtures - a deterministic model, so the suite is free, offline and repeatable.

The answer path really does call the pinned model in production. A test suite that does
the same would be slow, cost money on every run, and - worst of all - return different
text each time, so an assertion could only ever be vague. Instead we stub the one thing
that leaves the process: the OpenAI client inside ``app.llm``.

Everything above that seam stays real - prompt loading and version selection, the
`[n]` citation parse, the provenance stamp, the groundedness scorer and the eval gate
all run the shipped code against a fixed reply. That is what lets the gate assert an
exact pass rate.

Tests that genuinely want a live call live in ``tests_live/``, which ``pytest.ini`` leaves
out of the default run (``testpaths = tests``). Run them with a real key:

    pytest tests_live -q
"""
import os
from types import SimpleNamespace

import pytest

from app import config, llm

#: The canned reply for the SHIPPED prompt. It cites [1] and [2], so `_citations_in`
#: finds two citations and the scorer sees full coverage - what the golden set expects.
_REPLY = (
    "Clear the rotated logs in /var/log/billing to reclaim disk space, then restart "
    "the service [1]. If the disk refills within the hour, fix the logrotate "
    "configuration [2]."
)

#: The canned reply for any OTHER prompt version. answer-v3 is the pre-citation prompt,
#: so the model stops citing - which is the whole regression the eval gate exists to
#: catch. The stub has to honour the prompt version, or the gate test cannot see it.
_REPLY_UNCITED = (
    "The most likely issue is that /var/log/billing has filled the disk. Clear the "
    "rotated logs to reclaim space, then restart the service."
)


class _FakeCompletions:
    def create(self, **kwargs):
        cited = config.get_settings().prompt_version == "answer-v4"
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=_REPLY if cited else _REPLY_UNCITED),
                finish_reason="stop",
            )],
            usage=SimpleNamespace(
                prompt_tokens=180,
                completion_tokens=40,
                prompt_tokens_details=SimpleNamespace(cached_tokens=0),
            ),
        )


class _FakeClient:
    def __init__(self, *args, **kwargs):
        self.chat = SimpleNamespace(completions=_FakeCompletions())

    # The real OpenAI client is a context manager (see app/llm.py); the stub must
    # mirror that contract or `with OpenAI(...)` raises AttributeError under test.
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture(autouse=True)
def fake_settings(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY", "test-key"))
    # Pinned so the suite does not read the developer's .env: every id, threshold and
    # path the tests assert is set here, so a .env in the CWD cannot turn the suite red.
    monkeypatch.setenv("OPENAI_MODEL", "gpt-5.4-mini-2026-03-17")
    monkeypatch.setenv("EVAL_THRESHOLD", "0.80")
    monkeypatch.setenv("GOLDEN_SET_PATH", "data/golden_set.jsonl")
    # PROMPT_VERSION must be pinned too: the stub above is prompt-aware, so a developer
    # with answer-v3 in .env would otherwise get uncited answers in every test.
    monkeypatch.setenv("PROMPT_VERSION", "answer-v4")
    monkeypatch.setattr(llm, "OpenAI", _FakeClient)
    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()
