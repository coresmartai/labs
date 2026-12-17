"""The on-call roster - WHO may decide a remediation, and the name that goes on the audit trail.

The bearer token on /approve and /undo proves the caller holds the approver credential. It does
not say which person pressed the button, and an audit trail that reads "approved by: approver"
answers nothing after an incident. So the approver names themselves by email, and this module
checks that email against the on-call roster before the decision is accepted.

In production this is a call to the schedule service - PagerDuty's or Opsgenie's on-call API -
asking "is this person on call right now?". Here the roster is a list in config.py
(`oncall_roster`), so the check is deterministic and needs no network. The seam is the one
function below: swap its body for the API call and nothing else changes.
"""
from __future__ import annotations

import logging
import re

from app.config import get_settings

logger = logging.getLogger(__name__)

_EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")


class NotOnCall(Exception):
    """The named approver is not a valid email on the on-call roster (403)."""

    def __init__(self, approver: str) -> None:
        super().__init__(f"{approver!r} is not on the on-call roster")
        self.approver = approver


def verify_on_call(approver: str) -> str:
    """Return the approver's normalised email if they are on call, else raise `NotOnCall`."""
    email = approver.strip().lower()
    roster = {m.strip().lower() for m in get_settings().oncall_roster}
    if not _EMAIL.fullmatch(email) or email not in roster:
        logger.warning("decision refused: %r is not on call", approver)
        raise NotOnCall(approver)
    return email


# ── Paging - the stand-in for the pager (used by Project 32, Task 2) ─────────────

_pages: list[dict] = []


def page(contact: str, action_id: str, reason: str) -> None:
    """Page a person about an action. In production this calls the pager's API; here the page is
    recorded so the tests and the audit trail can see it."""
    _pages.append({"contact": contact, "action_id": action_id, "reason": reason})
    logger.warning("PAGE %s: action %s - %s", contact, action_id, reason)


def pages() -> list[dict]:
    """Every page sent so far, oldest first."""
    return list(_pages)


def reset_pages() -> None:
    """Test/ops helper - forget every page."""
    _pages.clear()
