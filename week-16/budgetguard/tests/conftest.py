"""Test fixtures - stub env so tests need no real key, no network, no GPU.

The suite runs on the SHIPPED defaults, whatever the developer's `.env` or shell says: every
setting is cleared from the environment, `.env` is not read, and only the few values the tests
need are set. A changed knob in your `.env` cannot turn the suite red, and an exported real key
can never make a test call the model.

`app/main.py` reads settings at import time, so all of this happens at conftest import (pytest
loads conftest before any test module). The SQLite store points at a throwaway file so the
persistence tests can simulate a restart without touching `costguard.db`; every process-level
store is reset around each test, and the throwaway file is deleted when the run ends.
"""
import os
import shutil
import tempfile
from pathlib import Path

from dotenv import dotenv_values

from app.config import Settings

# COSTGUARD_LIVE_LLM=1 (see tests/test_endpoint.py) sends the spy's calls to the real model, so it
# takes OPENAI_API_KEY - and nothing else - from .env; every other run gets a dummy key.
_LIVE = os.environ.get("COSTGUARD_LIVE_LLM") == "1"
_KEY = dotenv_values(Path(__file__).parent.parent / ".env").get("OPENAI_API_KEY") if _LIVE else None

for _name in Settings.model_fields:                 # no exported setting reaches the suite...
    os.environ.pop(_name.upper(), None)
Settings.model_config["env_file"] = None            # ...and neither does .env

os.environ["OPENAI_API_KEY"] = _KEY or "test-key"
if not _LIVE:
    # a dead local address: a model call no test meant to make fails here, on this machine,
    # instead of carrying the dummy key to the provider
    os.environ["OPENAI_BASE_URL"] = "http://127.0.0.1:9"
# A temp DB per test session, ALWAYS, so the suite can never empty a real store. The persistence
# tests need a REAL file (":memory:" dies with the connection, which is exactly what
# test_the_pause_survives_a_restart_and_can_still_be_approved is testing for).
_TMP_DIR = tempfile.mkdtemp(prefix="budgetguard-test-")
os.environ["DB_PATH"] = os.path.join(_TMP_DIR, "test.db")
os.environ["WEBHOOK_SECRET"] = "dev-webhook-secret"
os.environ["APPROVE_TOKEN"] = "dev-approver-token"
# Live diagnosis is LLM-backed; the suite runs the deterministic rule engine so it stays
# key-free, network-free, and reproducible (the webhook path honours this flag).
os.environ["USE_LLM_DIAGNOSIS"] = "false"

import pytest

from app import config, oncall, queue, sre, store
from app.cache import get_cache
from app.cost import get_ledger


@pytest.fixture(autouse=True)
def clean_state():
    """Clear the settings cache and every process-level store around each test."""
    config.get_settings.cache_clear()
    store.reset_connection()
    store.init_db()
    get_cache().reset()
    get_ledger().reset()
    queue.reset()
    sre.reset_actions()
    oncall.reset_pages()
    yield
    get_cache().reset()
    get_ledger().reset()
    queue.reset()
    sre.reset_actions()
    oncall.reset_pages()
    store.reset_connection()
    config.get_settings.cache_clear()


def pytest_sessionfinish(session, exitstatus):
    """Remove the throwaway DB directory - a test run leaves nothing behind."""
    store.reset_connection()
    shutil.rmtree(_TMP_DIR, ignore_errors=True)
