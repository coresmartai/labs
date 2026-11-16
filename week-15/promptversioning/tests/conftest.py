"""Test fixtures - stub env so tests need no real key, no network.

`app/main.py` reads settings at import time, so the key must exist before the test
module imports the app. We set a dummy key at conftest import (pytest loads conftest
before any test module) and clear the settings cache around each test.

The suite pins the SHIPPED defaults (classify@v3 active, the 0.8 threshold, the golden
set), so it must not read your own `.env` or the same settings exported in your shell: a
local ACTIVE_PROMPT_VERSION or REGRESSION_THRESHOLD would turn a correct test red. So `.env`
is switched off here, and every other setting is pinned to its shipped default - for the
test process only. Pinned, not just dropped: one test runs `regression_run.py` as a
subprocess, which reads `.env` again, and an environment variable beats `.env`.
"""
import os

if not os.environ.get("OPENAI_API_KEY"):       # unset OR exported empty - both are "no key"
    os.environ["OPENAI_API_KEY"] = "test-key"

import pytest

from app import config

config.Settings.model_config["env_file"] = None
for _name, _field in config.Settings.model_fields.items():
    if _name != "openai_api_key":
        os.environ[_name.upper()] = str(_field.default)


@pytest.fixture(autouse=True)
def clear_settings_cache():
    """The @lru_cache(maxsize=1) on get_settings must be cleared around each test."""
    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()
