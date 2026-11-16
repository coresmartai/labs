"""Test fixtures - stub env so tests need no real key, no network, no GPU.

`app/main.py` reads settings at import time, so the key must exist before the test
module imports the app. We set a dummy key at conftest import (pytest loads conftest
before any test module) and clear the settings cache around each test.

The suite pins the SHIPPED defaults (a threshold of 3, the tolerance, the pins), so it must
not read your own `.env` or the same settings exported in your shell: a local
PROMPT_VERSION or CIRCUIT_BREAKER_THRESHOLD would turn a correct test red. So `.env` is
switched off here and those variables are dropped - for the test process only.
"""
import os

if not os.environ.get("OPENAI_API_KEY"):       # unset OR exported empty - both are "no key"
    os.environ["OPENAI_API_KEY"] = "test-key"

import pytest

from app import config
from app import canary
from app.enforcement import reset_breaker

config.Settings.model_config["env_file"] = None
for _field in config.Settings.model_fields:
    if _field != "openai_api_key":
        os.environ.pop(_field.upper(), None)


@pytest.fixture(autouse=True)
def clear_settings_cache():
    """The @lru_cache(maxsize=1) on get_settings must be cleared around each test."""
    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()


@pytest.fixture(autouse=True)
def fresh_breaker():
    """The circuit breaker is module-level PROCESS state - deliberately, see enforcement.py.

    That is right for a server and poison for a test suite: a breaker left open by one test
    fails the next one for reasons that have nothing to do with it. Reset around every test.
    """
    reset_breaker()
    canary.reset()
    yield
    reset_breaker()
    canary.reset()
