"""The production path's configuration, asserted without a broker.

Celery is a dependency; Redis is not required to check that the app is wired the
way the docstrings claim. These tests fail if someone quietly drops `acks_late`
(which is what makes redelivery - and therefore idempotency - matter) or unbounds
the retries.
"""
import pytest

pytest.importorskip("celery", reason="celery is only needed for the QUEUE_BACKEND=celery path")

from app.config import get_settings   # noqa: E402


@pytest.fixture()
def celery_app_module():
    from app import celery_app as module
    return module


def test_broker_and_result_backend_come_from_settings(celery_app_module):
    app = celery_app_module.celery_app
    assert app.conf.broker_url == get_settings().redis_url
    assert app.conf.result_backend == get_settings().redis_url


def test_the_task_is_registered_under_a_stable_name(celery_app_module):
    assert "deploycore.run_job" in celery_app_module.celery_app.tasks


def test_delivery_guarantees_are_the_ones_idempotency_assumes(celery_app_module):
    conf = celery_app_module.celery_app.conf
    # Ack after the work, not before: a dying worker's message is redelivered.
    assert conf.task_acks_late is True
    assert conf.task_reject_on_worker_lost is True
    # One long AI job at a time per worker - no hoarding a batch while a peer idles.
    assert conf.worker_prefetch_multiplier == 1


def test_retries_are_bounded_and_backed_off(celery_app_module):
    task = celery_app_module.run_job_task
    assert task.max_retries == get_settings().job_max_retries
    assert task.retry_backoff is True
    assert task.retry_jitter is True


def test_the_nightly_eval_is_a_scheduled_job(celery_app_module):
    schedule = celery_app_module.celery_app.conf.beat_schedule
    assert "nightly-batch-eval" in schedule
    assert schedule["nightly-batch-eval"]["kwargs"]["kind"] == "batch_eval"
