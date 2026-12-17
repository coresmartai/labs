"""Event-driven SRE bot - webhook in, diagnosis + a *paused* remediation out.

This is the self-healing half of CostGuard, and it is deliberately NOT chat-driven. A
monitoring system POSTs a SIGNED alert; the handler verifies it, acknowledges with a 202, and
hands the diagnosis to a background job. The job diagnoses a likely cause, proposes a scoped
remediation, and then STOPS at a human approval gate. Nothing with blast radius runs until a
human says yes.

The lifecycle, in the order the code walks it:

    accepted   accept_alert()      - signature verified, fingerprint deduped, row written, 202 sent
    pending    run_diagnosis_job() - the background job diagnosed and proposed; the gate holds
    approved   decide(approve=True) - claimed for exactly one run (the bot claims it itself when
                                     approval_required is off)
    executed   _execute()          - the remediation ran
    execution_failed  _execute()   - approved, but the run raised (or a restart cut it off); the
                                     incident stays open and a human approves a retry or rejects it
    rejected   decide(approve=False) - runs NOTHING
    undone     undo()              - the executed action reversed (only where a reversal exists)
    diagnosis_failed  run_diagnosis_job() - the diagnoser never gave a usable answer within the cap

Three safety properties are baked in:
  - Idempotency  - a repeat of an alert whose incident is still OPEN (accepted, pending,
    approved, execution_failed) is deduped by fingerprint (a partial UNIQUE index in SQLite),
    so a flapping monitor cannot trigger two remediations. Once the incident is decided, the
    same alert firing again is a new incident and gets a new action.
  - Durability   - every state change goes to SQLite, so the pause survives a restart, and
    `recover_interrupted()` at startup puts back what a dead process left half-done.
  - Reversibility - every proposal carries a blast-radius rating and how it can be reversed:
    an exact undo, a compensating action, or none - and `undo()` runs the reversal it names.

Live diagnosis is LLM-backed - `use_llm_diagnosis` is True and `main.py` injects the frontier
diagnoser through the `diagnose_fn` seam. `rule_diagnose` is the deterministic default behind
that seam: the tests, the replay set and the live fallback all use it, key-free. An LLM
diagnoser can answer with something unusable, so the job re-asks it inside an `IterationBudget` -
up to `max_iterations` attempts, then the action is `diagnosis_failed`. An agent needs a cap.
"""
from __future__ import annotations

import hashlib
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Callable

from app import oncall, queue, store
from app.budget import IterationBudget, IterationCapExceeded
from app.classifier import whole_words
from app.config import get_settings
from app.cost import metered_request
from app.schemas import Alert, Diagnosis, PendingAction, RemediationProposal

logger = logging.getLogger(__name__)


def _utcnow() -> datetime:
    """The clock the approval expiry reads - one function, so a test can move time."""
    return datetime.now(timezone.utc)


class UnusableDiagnosis(Exception):
    """The diagnoser answered, but not with a diagnosis the job can act on - ask again."""


class Conflict(Exception):
    """A request arrived for an action in the wrong state (409).

    `decide()` raises it when the action is not at the gate - still `accepted` (the diagnosis has
    not landed yet) or `diagnosis_failed` (it never will); `undo()` raises it for anything not
    `executed` (an action already `undone` is a no-op, not a conflict).
    The status travels with the exception so the route can say which.
    """

    def __init__(self, action_id: str, status: str) -> None:
        super().__init__(f"action {action_id} is '{status}' - not in a state that allows this")
        self.action_id = action_id
        self.status = status


class NotReversible(Exception):
    """An undo arrived for a one-way action - there is nothing to run (409)."""

    def __init__(self, action_id: str) -> None:
        super().__init__(f"action {action_id} is one-way - no undo exists")
        self.action_id = action_id


# ── Deterministic diagnosis + proposal (the reproducible default) ────────────────

# Failure signatures, checked in this order - the first category whose cue appears wins. A named
# CAUSE beats a SYMPTOM: "disk full, writes erroring" is a disk problem, not a bad deploy, and
# "connection pool exhausted, queries timing out" is the pool, not load - so the four causes come
# first, then errors, then slowness, the most generic symptom of all.
# Whole words only (the classifier's rule): "oom" must not fire inside "room", nor "lag" inside
# "flag". The DESCRIPTION is matched, never the service name - a service called "queue-worker"
# does not make every one of its alerts a queue problem.
_SIGNATURES = [(cat, whole_words(cues)) for cat, cues in (
    ("memory", ("memory", "oom", "oomkilled", "heap")),
    # qualified on purpose: a bare "pool" or "connection" also fires on a thread pool or a refused
    # upstream connection, a bare "database" on a busy database, and a bare "volume" on request
    # volume
    ("db_pool", ("connection pool", "db pool", "deadlock")),
    ("disk", ("disk", "storage", "disk volume", "volume full", "no space")),
    ("queue", ("queue", "backlog", "lag")),
    ("bad_deploy", ("error rate", "error", "5xx", "5xxs", "exception", "crash")),
    ("saturation", ("latency", "slow", "slower", "p95", "p99", "timeout", "timed out", "timed-out",
                    "time out", "timing out", "request volume")),
)]


def _categorize(alert: Alert) -> str:
    """Bucket the alert into a known failure category from its description - deterministic."""
    t = alert.description.lower()
    for cat, cue in _SIGNATURES:
        if cue.search(t):
            return cat
    return "unknown"


_CAUSE = {
    "saturation": "Resource saturation on the hot path - traffic above current capacity.",
    "bad_deploy": "A recent deploy or a failing dependency is raising the error rate.",
    "memory": "Memory leak or an undersized instance approaching its limit.",
    "db_pool": "Database connection pool exhausted - clients waiting on connections.",
    "queue": "Consumer throughput has fallen below producer rate; the queue is backing up.",
    "disk": "Disk is filling; the volume is close to full.",
    "unknown": "No known signature matched - needs manual triage.",
}

# category -> (action, reversibility, what POST /undo runs, base blast radius)
_ACTION = {
    "saturation": ("Scale out {svc} by one replica", "undo",
                   "Scale in {svc} by one replica", "low"),
    "bad_deploy": ("Roll back {svc} to the previous release", "compensating",
                   "Roll {svc} forward to the release that was rolled back", "medium"),
    "memory": ("Restart {svc} instances with a raised memory limit", "compensating",
               "Restart {svc} instances with the previous memory limit", "medium"),
    "db_pool": ("Raise the {svc} DB connection-pool size and recycle stale connections",
                "compensating", "Restore the previous {svc} DB connection-pool size", "medium"),
    "queue": ("Scale out {svc} consumers to drain the backlog", "undo",
              "Scale in {svc} consumers", "low"),
    "disk": ("Expand the {svc} volume and prune rotated logs", "none",
             None, "medium"),                     # pruned logs are gone; volumes rarely shrink
    "unknown": ("Page a human - no safe automated remediation", "none",
                None, "high"),                          # nothing automated, so nothing to reverse
}


def rule_diagnose(alert: Alert) -> Diagnosis:
    """Deterministic root-cause diagnosis from the alert signature."""
    cat = _categorize(alert)
    confidence = 0.4 if cat == "unknown" else 0.8
    logger.info("sre diagnose service=%s category=%s", alert.service, cat)
    return Diagnosis(
        summary=f"{alert.severity.upper()} on {alert.service}: {alert.description}",
        likely_cause=_CAUSE[cat],
        confidence=confidence,
        diagnosed_by="rules",
    )


def propose(alert: Alert) -> RemediationProposal:
    """Propose a scoped remediation for the alert's category, rated for blast radius and undo."""
    cat = _categorize(alert)
    template, reversibility, undo_template, base_blast = _ACTION[cat]
    blast = "high" if alert.severity == "critical" else base_blast
    return RemediationProposal(
        action=template.format(svc=alert.service),
        target=alert.service,
        reversibility=reversibility,
        undo_action=undo_template.format(svc=alert.service) if undo_template else None,
        blast_radius=blast,
    )


# ── Fingerprint / idempotency ────────────────────────────────────────────────────

def fingerprint(alert: Alert) -> str:
    """Stable dedupe key - the same service+description must not double-remediate.

    Severity is left out on purpose: the same incident escalating from high to critical is still
    the same incident. `accept_alert()` raises the open action's severity instead.

    The pair is JSON-encoded rather than joined with a bare separator, so a separator character
    inside either field can never make two incidents collide: service "a|b" + description "c" and
    service "a" + description "b|c" stay two fingerprints.
    """
    raw = json.dumps([alert.service, alert.description])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


_SEVERITY_RANK = {"low": 0, "medium": 1, "high": 2, "critical": 3}


def _escalate(action: PendingAction, alert: Alert) -> PendingAction:
    """A repeat that arrives MORE severe raises the open action's severity (and re-rates the
    blast radius of a proposal still waiting on a human - at the gate, or waiting for a retry
    after a failed run) - an escalation is never swallowed.

    One read-modify-write in the store, so it cannot undo a concurrent decision or diagnosis.
    """
    if _SEVERITY_RANK[alert.severity] <= _SEVERITY_RANK[action.alert.severity]:
        return action

    def raise_severity(a: PendingAction) -> bool:
        if a.status not in store.OPEN_STATUSES or \
                _SEVERITY_RANK[alert.severity] <= _SEVERITY_RANK[a.alert.severity]:
            return False
        a.alert = a.alert.model_copy(update={"severity": alert.severity})
        if a.status in ("pending", "execution_failed"):
            a.proposal = propose(a.alert)
        return True

    stored, raised = store.update(action.id, raise_severity)
    if raised:
        logger.warning("action %s escalated to %s", action.id, alert.severity)
    return stored or action


# ── The pause/resume lifecycle ───────────────────────────────────────────────────

def accept_alert(alert: Alert) -> tuple[PendingAction, bool]:
    """The 202 half: dedupe, persist an `accepted` action, queue the diagnosis. No LLM, no wait.

    Returns `(action, duplicate)`. While the incident is open, a duplicate gets the EXISTING
    action back (escalated if the repeat is more severe) and NOTHING is queued - one incident,
    one remediation, however many times the monitor fires it.
    """
    fp = fingerprint(alert)
    action = PendingAction(id=uuid.uuid4().hex[:8], alert=alert, diagnosis=None,
                           proposal=None, status="accepted", fingerprint=fp)
    while not store.create(action):         # the database decides - see store.create()
        existing = store.get_open_by_fingerprint(fp)
        if existing is None:
            continue                        # it was decided in between - this alert is new
        logger.warning("duplicate alert (fingerprint=%s) - returning open action %s",
                       fp, existing.id)
        return _escalate(existing, alert), True

    queue.enqueue({"action_id": action.id, "alert": alert.model_dump()})
    logger.info("accepted alert %s for %s (status=accepted, queued)", action.id, alert.service)
    return action, False


def resolve_alert(alert: Alert) -> PendingAction | None:
    """TODO(TASK 3): mark the open incident with this fingerprint as resolved (never open one).
    Return the marked action, or None when no incident with this fingerprint is open."""
    raise NotImplementedError("Task 3")


def still_needed(action: PendingAction) -> str | None:
    """TODO(TASK 3): None if the fix is still needed, else the reason to skip it."""
    return None


def run_diagnosis_job(
    diagnose_fn: Callable[[Alert], Diagnosis] | None = None,
) -> PendingAction | None:
    """The background half: take ONE job off the queue, diagnose, propose, and pause.

    Runs inside an `IterationBudget` - the bounded agent loop. Every attempt costs one step; a
    diagnoser that raises `UnusableDiagnosis` is asked again, and one that never converges is
    stopped at `max_iterations` with the action marked `diagnosis_failed` rather than burning money
    forever. Nothing executes here: the job's terminal state is `pending`, at the gate.
    """
    job = queue.fetch()
    if job is None:
        return None
    action = store.get(job["action_id"])
    if action is None:
        logger.warning("queued job references unknown action %s", job["action_id"])
        return None

    diagnose = diagnose_fn or rule_diagnose
    budget = IterationBudget()
    try:
        # The job's own meter: what each attempt bills lands here, so the diagnoser can hold all
        # of this alert's attempts, together, under the cost ceiling.
        with metered_request():
            while True:
                budget.step()               # every attempt costs one iteration
                try:
                    action.diagnosis = diagnose(action.alert)
                    break
                except UnusableDiagnosis as exc:
                    logger.warning("action %s: attempt %d/%d unusable (%s) - asking again",
                                   action.id, budget.used, budget.limit, exc)
    except IterationCapExceeded as exc:
        reason = str(exc)                   # "iteration_cap_exceeded (max 8)"

        def give_up(a: PendingAction) -> bool:
            if a.status != "accepted":
                return False
            a.status = "diagnosis_failed"
            a.result = reason
            return True

        logger.error("action %s failed: %s", action.id, exc)
        return store.update(action.id, give_up)[0] or action

    diagnosis = action.diagnosis

    def settle(a: PendingAction) -> bool:
        # the row as stored NOW - a repeat may have escalated its severity while we diagnosed
        if a.status != "accepted":
            return False
        a.diagnosis = diagnosis
        a.proposal = propose(a.alert)
        a.status = "pending"
        # TODO(TASK 2): record when the action reached the gate.
        return True

    action = store.update(action.id, settle)[0] or action
    logger.info("action %s diagnosed (status=%s, %d/%d iterations)",
                action.id, action.status, budget.used, budget.limit)

    if not get_settings().approval_required:
        # No human gate: the bot claims the action itself, the way decide() does, so an approve
        # landing at the same moment finds it `approved` and cannot run it a second time.
        def auto_claim(a: PendingAction) -> bool:
            if a.status != "pending":
                return False
            a.status = "approved"
            return True

        stored, claimed = store.update(action.id, auto_claim)
        return _execute(stored) if claimed else (stored or action)
    return action


def handle_alert(alert: Alert,
                 diagnose_fn: Callable[[Alert], Diagnosis] | None = None) -> PendingAction:
    """Accept + diagnose in one call - the synchronous path the tests and the replay set use.

    The HTTP route does NOT call this: it calls `accept_alert` and hands `run_diagnosis_job`
    to BackgroundTasks so the 202 goes out immediately. Same two steps, same queue seam - the
    only difference is who waits for the second one.
    """
    action, duplicate = accept_alert(alert)
    if duplicate:
        return action
    # FIFO: any job queued ahead of this one is diagnosed first, exactly as a worker would.
    while (done := run_diagnosis_job(diagnose_fn)) is not None:
        if done.id == action.id:
            return done
    return store.get(action.id) or action


def decide(action_id: str, approve: bool, approver: str = "oncall@example.com",
           run_fn: Callable[[PendingAction], str] | None = None,
           recheck_fn: Callable[[PendingAction], str | None] | None = None) -> PendingAction:
    """Resume a paused action: approve -> execute, reject -> stop. Idempotent once decided.

    The decision is claimed with one atomic `pending|execution_failed -> approved|rejected`
    read-modify-write in the store, so of any number of concurrent approvals exactly one
    executes; the others get the action back as it stands. An `execution_failed` action is
    decided the same way: approving it is the human-approved retry, rejecting it closes the
    incident.

    `run_fn` carries the remediation out (`_simulated_run` by default) - the same kind of seam
    `run_diagnosis_job` has for the diagnoser. `recheck_fn` is the check before acting
    (`still_needed` by default, Task 3).

    Task 2: a `pending` action older than `approval_ttl_s` cannot be approved or rejected. The
    claim that finds it overdue marks it `expired` instead, the escalation contact is paged once,
    and the caller gets `Conflict(..., "expired")` - a 409.
    """
    action = store.get(action_id)
    if action is None:
        raise KeyError(action_id)
    if action.status in ("approved", "executed", "rejected", "undone", "skipped"):
        # already decided - or being executed by the request that won the claim
        logger.info("action %s already %s - no-op", action_id, action.status)
        return action
    if action.status not in ("pending", "execution_failed"):
        # "accepted" - the diagnosis has not landed yet; "diagnosis_failed" - the job gave up.
        # Either way there is no proposal to act on, so this is a 409, not a guess at what to
        # remediate.
        raise Conflict(action_id, action.status)


    def claim(a: PendingAction) -> bool:
        if a.status not in ("pending", "execution_failed"):
            return False                    # another decision won the claim
        # TODO(TASK 2): an overdue pending action is marked expired here instead of decided.
        a.status = "approved" if approve else "rejected"
        a.decided_by = approver
        return True

    action, claimed = store.update(action_id, claim)
    if not claimed:
        return action
    if not approve:
        logger.info("action %s rejected by %s", action_id, approver)
        return action
    logger.info("action %s approved by %s - executing", action_id, approver)
    return _execute(action, run_fn, recheck_fn)


def expire_overdue(now: datetime | None = None) -> list[str]:
    """TODO(TASK 2): expire every pending action older than approval_ttl_s, page the
    escalation contact once for each, and return the ids expired."""
    return []


def _simulated_run(action: PendingAction) -> str:
    """The remediation itself - simulated: a real bot calls the platform's API here."""
    return f"Executed: {action.proposal.action}"


def _execute(action: PendingAction,
             run_fn: Callable[[PendingAction], str] | None = None,
             recheck_fn: Callable[[PendingAction], str | None] | None = None) -> PendingAction:
    """Carry out the remediation and stamp the result: `executed`, or `execution_failed`.

    A run that raises does not crash the request and is not retried automatically: the action
    goes to `execution_failed` with the error as its result, the incident stays open, and the
    next step is a human's (approve again to retry, or reject).
    """
    if action.proposal is None:             # only a claimed action with a proposal gets here
        raise Conflict(action.id, action.status)
    # TODO(TASK 3): check again before acting. Read the stored row, and if `recheck_fn` (or
    # still_needed) gives a reason, mark it "skipped" with that reason and return it.
    try:
        result, status = (run_fn or _simulated_run)(action), "executed"
    except Exception as exc:
        result, status = f"Execution failed: {exc}", "execution_failed"
        logger.error("action %s execution failed: %s", action.id, exc)

    def finish(a: PendingAction) -> bool:
        if a.status != "approved":          # only the run that claimed the action records it
            return False
        a.result, a.status = result, status
        return True

    action = store.update(action.id, finish)[0] or action
    logger.info("action %s %s", action.id, action.status)
    return action


def _simulated_undo(action: PendingAction) -> str:
    """The reversal itself - simulated: a real bot calls the platform's API here."""
    return f"Undone: {action.proposal.undo_action}"


def undo(action_id: str, approver: str = "oncall@example.com",
         undo_fn: Callable[[PendingAction], str] | None = None) -> PendingAction:
    """Reverse an executed remediation by running its `undo_action`.

    Only an `executed` action can be undone (409 otherwise), and only one with a reversal: an
    exact "undo" or a "compensating" action. A one-way action raises `NotReversible` (409). The
    `executed -> undone` step is one atomic read-modify-write, so of any number of concurrent
    undos exactly one runs the reversal; undoing twice is a no-op. A reversal that raises leaves
    the action `executed` with the error in its result - the remediation is still in place, and
    the undo can be tried again.

    `undo_fn` carries the reversal out (`_simulated_undo` by default) - the same kind of seam as
    `decide()`'s `run_fn`. It runs inside the claim, which suits a simulated reversal; a real
    platform call takes seconds, so it would run outside the transaction behind a state of its
    own, the way `decide()` claims `approved` before it runs the remediation.
    """
    action = store.get(action_id)
    if action is None:
        raise KeyError(action_id)
    if action.status == "undone":
        logger.info("action %s already undone - no-op", action_id)
        return action
    if action.status != "executed":
        raise Conflict(action_id, action.status)
    if action.proposal is None or action.proposal.reversibility == "none":
        raise NotReversible(action_id)

    def reverse(a: PendingAction) -> bool:
        if a.status != "executed":
            return False                    # a concurrent undo won the claim
        try:
            note = (undo_fn or _simulated_undo)(a)
        except Exception as exc:
            a.result = f"{a.result} | Undo failed: {exc}"     # still executed - try again
            logger.error("action %s undo failed: %s", a.id, exc)
            return True
        a.status = "undone"
        a.result = f"{a.result} | {note}"
        a.undone_by = approver
        return True

    action, written = store.update(action_id, reverse)
    if written and action.status == "undone":
        logger.info("action %s undone by %s (%s)", action_id, approver,
                    action.proposal.reversibility)
    return action


_INTERRUPTED = ("Execution interrupted: the process stopped before the outcome was recorded - "
                "verify the system before approving a retry")


def recover_interrupted() -> list[str]:
    """Startup recovery - put back what a dead process left half-done. Returns the re-queued ids.

    Two states only ever exist WHILE a process is working on them, so finding one at startup
    means the process that owned it died:
      - `accepted`: its diagnosis job lived in the in-memory queue, which died too. The job is
        safe to run again, so it is re-queued; the caller runs one job per returned id.
      - `approved`: the run was claimed and may or may not have happened. Nobody knows, so it
        becomes `execution_failed` - the state where a human checks and approves a retry or
        rejects it. Silently re-running it could remediate twice.

    It runs before this process takes traffic, and it assumes this is the only process using the
    database (a second worker starting up would fail a run the first is still executing).
    """
    requeued = []
    for action in store.list_with_status("accepted"):
        queue.enqueue({"action_id": action.id, "alert": action.alert.model_dump()})
        requeued.append(action.id)

    def interrupted(a: PendingAction) -> bool:
        if a.status != "approved":
            return False
        a.status, a.result = "execution_failed", _INTERRUPTED
        return True

    for action in store.list_with_status("approved"):
        if store.update(action.id, interrupted)[1]:
            logger.warning("action %s was mid-run at shutdown - marked execution_failed", action.id)
    if requeued:
        logger.warning("re-queued %d undiagnosed action(s): %s", len(requeued), ", ".join(requeued))
    return requeued


def get_action(action_id: str) -> PendingAction | None:
    return store.get(action_id)


def list_actions() -> list[PendingAction]:
    return store.list_all()


def reset_actions() -> None:
    """Test/ops helper - clear the action store and the queue."""
    store.reset()
    queue.reset()
