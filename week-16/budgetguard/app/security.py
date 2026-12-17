"""Webhook signature verification + approver auth - the two locks on the SRE bot.

An unsigned webhook is a remediation button anyone on the internet can press, and an
unauthenticated approve route is the same hole in a different wall. Both are closed here, and
both failures surface as the same status: **401**.

The verification is an HMAC-SHA256 over the RAW request body with a shared secret - the same
shape GitHub (`X-Hub-Signature-256: sha256=<hex>`) and PagerDuty (`X-PagerDuty-Signature:
v1=<hex>`) use. A signature proves WHO sent a delivery, never WHEN, so BudgetGuard adds a
replay window (Project 32, Task 1): the sender signs `event_id.timestamp.body`, the way the
Standard Webhooks spec does, and the receiver refuses a timestamp more than
`webhook_tolerance_s` (300) from now and an event id it has already seen. Two more details
matter and neither is optional:

  1. Sign the RAW BYTES, never a re-serialised dict. Re-encoding JSON changes key order and
     whitespace, and the signature stops matching for reasons that have nothing to do with
     security.
  2. Compare with `hmac.compare_digest`, never `==`. A plain string compare returns as soon
     as two bytes differ, and that timing difference is enough to let an attacker recover a
     valid signature one byte at a time. `compare_digest` takes the same time wherever the
     bytes differ (it can reveal the length, which is no secret here) - that is the point of it.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import time

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

# The header a signed delivery must carry. Value format: "sha256=<hex digest>".
WEBHOOK_SIG_HEADER = "X-CostGuard-Signature"
# Task 1: the two headers the replay window needs. Both are inside the signature.
WEBHOOK_TS_HEADER = "X-CostGuard-Timestamp"     # unix seconds, as the sender's clock saw it
WEBHOOK_ID_HEADER = "X-CostGuard-Event-Id"      # unique per delivery, stable across its retries


class SignatureError(Exception):
    """The webhook signature was missing, malformed, or did not match."""


class StaleDelivery(SignatureError):
    """Task 1: a correctly signed delivery whose timestamp is outside the replay window (401)."""


class AuthError(Exception):
    """The caller did not present a valid approver bearer token."""


def insecure_defaults() -> list[str]:
    """The two shared secrets still at their shipped dev values - checked once at startup.

    They are fine on a laptop and a remediation button for anyone once the app is reachable, so
    the app says so out loud rather than booting silently with them.
    """
    settings = get_settings()
    found = [name for name in ("webhook_secret", "approve_token")
             if getattr(settings, name) == Settings.model_fields[name].default]
    for name in found:
        logger.warning("%s is the shipped dev value - set your own before the app is reachable "
                       "from anywhere but this machine", name.upper())
    return found


def compute_signature(body: bytes, secret: str, timestamp: str | None = None,
                      event_id: str | None = None) -> str:
    """The signature a legitimate sender computes.

    Task 1: over `event_id.timestamp.body`, so neither the id nor the timestamp can be changed
    without breaking it. Called without them, it signs the body alone (the CostGuard scheme,
    which this receiver now refuses).
    """
    # TODO(TASK 1): sign `event_id.timestamp.body` when both are given, the body alone otherwise.
    message = body
    digest = hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def verify_webhook(body: bytes, header_value: str | None, timestamp: str | None = None,
                   event_id: str | None = None, now: float | None = None) -> None:
    """Raise `SignatureError` unless `header_value` is a valid signature over this delivery.

    Task 1: the timestamp and event id are required and signed, and a correctly signed delivery
    whose timestamp is more than `webhook_tolerance_s` from `now`, in either direction, raises
    `StaleDelivery`. The signature is checked FIRST, so an unsigned request never learns
    anything about the window. Remembering event ids is the store's job (`store.claim_event`).

    A no-op only when `webhook_require_signature` is False (an escape hatch for local
    experiments - it is True by default and must stay True anywhere real).
    """
    settings = get_settings()
    if not settings.webhook_require_signature:
        logger.warning("webhook signature verification is DISABLED - do not run like this")
        return

    if not header_value or not header_value.startswith("sha256="):
        raise SignatureError("missing or malformed signature header")

    # TODO(TASK 1): require the timestamp and event id, sign them with the body, and after the
    # signature matches, raise StaleDelivery if the timestamp is outside webhook_tolerance_s.
    expected = compute_signature(body, settings.webhook_secret)
    # CONSTANT-TIME COMPARE - never `expected == header_value`. Bytes, not str: compare_digest
    # refuses a non-ASCII str, and a header can carry any byte an attacker likes.
    if not hmac.compare_digest(expected.encode("utf-8"), header_value.encode("utf-8")):
        raise SignatureError("signature mismatch")


def verify_approver(authorization: str | None) -> None:
    """Raise `AuthError` unless `authorization` is a valid `Authorization: Bearer <token>`.

    The token proves the caller holds the approver credential; WHO they are is the on-call
    check in app/oncall.py.
    """
    settings = get_settings()
    if not authorization or not authorization.lower().startswith("bearer "):
        raise AuthError("missing bearer token")
    token = authorization.split(" ", 1)[1].strip()
    # CONSTANT-TIME COMPARE here too - the approve token is a secret like any other.
    if not hmac.compare_digest(token.encode("utf-8"), settings.approve_token.encode("utf-8")):
        raise AuthError("bad bearer token")
