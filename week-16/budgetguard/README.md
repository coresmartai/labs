# BudgetGuard - Week 16, Project 32

CostGuard, made safe to leave running. The same cost router and SRE bot you ran in
Section 3, with five gaps closed: a replay window on the webhook, approvals that expire
and escalate, a check before acting, spend attributed to a team and a feature, and a
daily budget per team.

Fill in every line marked `TODO(you)` before you submit.

- Demo video (2 to 4 minutes, unlisted link): TODO(you)
- Name and cohort: TODO(you)

## 1. Layout

```
app/
  security.py    HMAC over event_id.timestamp.body, and the window      (TASK 1)
  store.py       SQLite: paused actions, plus the seen event ids        (TASK 1)
  main.py        routes: replay answer, resolve events, 409 and 422     (TASKS 1 to 4)
  sre.py         expiry and escalation; resolve and the check before acting (TASKS 2, 3)
  oncall.py      the roster, plus page() - the stand-in for the pager   (given)
  router.py      team and feature on every record; the daily budget     (TASKS 4, 5)
  cost.py        the ledger: spend by team and feature, refusals        (TASKS 4, 5)
  budget.py      the two caps, plus TeamBudgetExceeded                  (given)
  config.py      every new setting, at the end, one block per task      (given)
  schemas.py     every new field, already declared                      (given)
  classifier.py, cache.py, llm.py, queue.py   unchanged from CostGuard
data/            the routing set, the alert replay set, the tokenizer vocabulary
tests/
  test_endpoint.py             the CostGuard contract you must keep green
  test_tasks.py                the five task groups (fail on the starter)
  test_no_committed_secrets.py no key in anything you would commit
eval_run.py      the routing gate: must still PASS
```

## 2. Setup (Git Bash on Windows, Terminal on macOS)

```bash
python -m venv .venv
source .venv/Scripts/activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # then put your real key in .env
python -m pytest -q
python eval_run.py
uvicorn app.main:app --reload --reload-dir app
```

The tests and the gate need no key and spend nothing.

## 3. The five tasks

| # | Task | Where | Marks |
|---|---|---|---|
| 1 | Replay window: sign `event_id.timestamp.body`, refuse a timestamp more than `WEBHOOK_TOLERANCE_S` from now (401 `stale_delivery`), answer a repeated event id with 200 and the first receipt, and remember ids across a restart | `security.py`, `store.py`, `main.py` | 4 |
| 2 | Approval expiry: record `pending_since`; a decision after `APPROVAL_TTL_S` marks the action `expired`, pages `ESCALATION_CONTACT` once and answers 409 `approval_expired`; `expire_overdue()` sweeps | `sre.py`, `main.py` | 4 |
| 3 | Check before acting: a `"state": "resolved"` alert marks the open incident resolved and never opens one; an approved fix whose incident resolved is `skipped`, with the reason; a re-fire clears `resolved` | `sre.py`, `main.py` | 4 |
| 4 | Attribution: `team` and `feature` on every cost record (`untagged` when absent); a team not in `TEAMS` is a 422 before any call; `/report` shows `by_team`, `by_feature`, `untagged_cost_usd` | `main.py`, `router.py`, `cost.py` | 3 |
| 5 | Daily budget per team: spend since 00:00 UTC plus the projected cost over `TEAM_DAILY_BUDGET_USD` is refused before the call (429); a free cache hit is never refused; refusals are counted in `/report` | `router.py`, `cost.py` | 3 |
| | README, decisions and demo | this file | 2 |

Each location is marked `TODO(TASK n)`. When you are done, `python -m pytest -q` shows no
failures and `python eval_run.py` still prints `VERDICT : PASS`. Do not edit `tests/` or
`data/`.

### The webhook a Project 32 sender sends

```
X-CostGuard-Event-Id:  evt-7f3a9c        unique per delivery, the same on every retry of it
X-CostGuard-Timestamp: 1766300000        unix seconds
X-CostGuard-Signature: sha256=<hex>      HMAC-SHA256(secret, "evt-7f3a9c.1766300000." + raw body)
```

Signing in Git Bash, for your demo:

```bash
printf '%s' '{"service":"auth-service","severity":"high","description":"p95 latency spiked over 400ms"}' > alert.json
TS=$(date +%s); ID=evt-$RANDOM$RANDOM
SIG=$(python -c "import hmac,hashlib,sys; b=open('alert.json','rb').read(); print('sha256='+hmac.new(b'dev-webhook-secret', f'{sys.argv[1]}.{sys.argv[2]}.'.encode()+b, hashlib.sha256).hexdigest())" "$ID" "$TS")
curl -s -X POST localhost:8000/webhook/alert -H "Content-Type: application/json" \
  -H "X-CostGuard-Event-Id: $ID" -H "X-CostGuard-Timestamp: $TS" -H "X-CostGuard-Signature: $SIG" \
  --data-binary @alert.json
```

Send the same command twice and the second answer is a 200 with the first receipt.

## 4. Decisions I made

TODO(you): three to six bullets, one per task where you made a real choice, with the
alternative you rejected. For example: why a replay answers 200 rather than 409; where the
expiry check runs; why a cache hit is never refused.

## 5. What this does not do

- Remediation, undo and paging are simulated. `oncall.page()` records the page; a real
  build calls the pager's API there.
- The ledger and the budget counters live in one process's memory. Several replicas would
  each see only their own spend; a real build keeps them in a shared store.
- The queue is still an in-memory list: no redelivery while the process runs (CostGuard's
  README, "Deliberate simplifications", still applies).
- The browser UI and the notebook from CostGuard are not included; they sign alerts the old
  way.

TODO(you): add anything your build still does not do.

## 6. AI assistance

TODO(you): which tools you used, for which parts, and one place you rejected or corrected
what the assistant produced.
