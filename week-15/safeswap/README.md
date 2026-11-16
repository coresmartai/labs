# SafeSwap - Week 15, Project 30

ReliabilityKit, made safe to change. The same toolkit you ran in Section 3 - the
hallucination debugger, the enforcement ladder, the frozen-set upgrade gate and the
versioned prompts - with five gaps closed so a model upgrade can be shipped, watched
and undone without a fire drill.

Fill in every line marked `TODO(you)` before you submit.

- Demo video (2 to 4 minutes, unlisted link): TODO(you)
- Name and cohort: TODO(you)

## 1. Layout

```
app/
  config.py        settings: pins, VETO_WEIGHT, CANARY_*, DECISION_LOG_PATH
  debugger.py      the decision tree, plus the memory leaf          (TASK 1)
  upgrade.py       frozen-set A/B, weights and the veto             (TASK 2)
  main.py          routes; the ruler check on /upgrade-check         (TASK 3)
  canary.py        sticky routing, runtime share, the halt rule      (TASK 4)
  decision_log.py  appends one entry per logged upgrade run          (TASK 5)
  enforcement.py, prompts.py, llm.py, schemas.py   unchanged in spirit
data/
  frozen_test_set.json     the shipped 10-case ruler (never edited)
  frozen_test_set_v2.json  a NEW, weighted 12-case version
tests/
  test_endpoint.py   the ReliabilityKit contract you must keep green
  test_tasks.py      the five task groups (fail on the starter)
```

## 2. Setup (Git Bash on Windows, Terminal on macOS)

```bash
python -m venv .venv
source .venv/Scripts/activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # then put your real key in .env
python -m pytest -q
uvicorn app.main:app --reload
```

## 3. The five tasks

| # | Task | Where | Marks |
|---|---|---|---|
| 1 | A fifth leaf: memory, after prompt ambiguity and before model mismatch | `app/debugger.py`, `app/schemas.py` | 4 |
| 2 | Weighted scoring on the v2 set, and a veto when a high-weight case regresses | `app/upgrade.py` | 4 |
| 3 | `/upgrade-check` refuses (409) a run whose ruler is not the one expected | `app/main.py` | 4 |
| 4 | Canary routing: sticky, runtime share, rollback by setting 0, automatic halt | `app/canary.py`, `app/main.py` | 4 |
| 5 | `log: true` appends a decision-log entry | `app/decision_log.py`, `app/main.py` | 2 |
| | Memo, README and demo | this file, `MEMO.md` | 2 |

Each location is marked `TODO(TASK n)`. When you are done, `python -m pytest -q`
must show **64 passed**. On the starter it shows 52 passed and 12 failed.
Do not edit `tests/`.

## 4. Decisions I made

TODO(you): three to six bullets, one per task where you made a real choice, with the
alternative you rejected.

## 5. What this does not do

- Canary state lives in one process's memory. Several replicas would each keep their own
  split and counters; a real system keeps the split in shared config and the counts in a
  metrics store.
- The halt rule compares failure rates only. Quality and cost per request need longer
  windows and belong in the final promotion step, not the fast halt.
- The decision log records the verdict; a human still signs it.

TODO(you): add anything your build still does not do.

## 6. AI assistance

TODO(you): which tools you used, for which parts, and one place you rejected or corrected
what the assistant produced.
