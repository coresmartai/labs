# WatchCore - Week 14, Project 28

DeployCore, made watchable. The same service you met in Week 14's builds: a FastAPI
answer path wrapped in a real OpenTelemetry trace, a background queue for ingestion
and the nightly eval, and a CI pipeline with an eval gate. Project 28 turns its raw
signals into the four an AI product is run on: **cost, latency, quality and volume**.

Fill in every line marked `TODO(you)` before you submit.

- Demo video (2 to 4 minutes, unlisted link): TODO(you)
- Name and cohort: TODO(you)

## 1. Layout

```
app/
  config.py      settings (.env): EVAL_THRESHOLD, PRICE_TABLE_VERSION, LATENCY_BUCKETS_MS, ...
  pricing.py     cost from a versioned price table            (TASK 1)
  prices/        prices-2026-11.json (active), prices-2026-08.json (previous)
  metrics.py     the /ask latency histogram and its quantiles  (TASK 2)
  alerts.py      nightly eval history and the drift alert       (TASK 3)
  otel.py        the real OTel SDK, the semconv/CUSTOM split    (TASK 4)
  llm.py         the answer call (stubbed embedder)
  scoring.py     groundedness, shared by /ask, the nightly eval and the gate
  tasks.py       job bodies: run_ingest, run_batch_eval
  queue.py, jobs.py, celery_app.py   the queue, unchanged from the async build
  main.py        routes: /ask, /metrics/latency, /alerts, /version, /ingest, /jobs, ...
eval_gate.py     the CI eval gate (exit 0, 1 or 2)              (TASK 5)
.github/workflows/ci.yml   test -> eval-gate -> build -> deploy (TASK 5)
tests/
  test_*.py      the contract you must keep green
  test_tasks.py  the five task groups (fail on the starter)
```

## 2. Setup (Git Bash on Windows, Terminal on macOS)

Python 3.12. No Docker and no Redis needed.

```bash
python -m venv .venv
source .venv/Scripts/activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # then put your real key in .env
python -m pytest -q
uvicorn app.main:app --reload --reload-dir app
```

Open http://localhost:8000 for the UI, or use curl:

```bash
curl -s -X POST localhost:8000/ask -H "Content-Type: application/json" -d '{"question": "billing-api readiness is failing", "user_id": "u-42"}'
curl -s localhost:8000/metrics/latency
curl -s -X POST localhost:8000/batch-eval -H "Content-Type: application/json" -d '{"sample": 5}'
curl -s localhost:8000/alerts
python eval_gate.py
```

## 3. The five tasks

| # | Task | Where | Marks |
|---|---|---|---|
| 1 | Cost from a versioned price table; cached tokens are a subset of input; stamp the table version on the span | `app/pricing.py`, `app/llm.py`, `app/main.py` | 4 |
| 2 | Latency percentiles from a configured histogram; merge histograms, never average quantiles; `/metrics/latency` with no mean | `app/metrics.py`, `app/main.py` | 4 |
| 3 | Record every nightly eval; page on N consecutive runs below one shared `EVAL_THRESHOLD`; alerts carry the version triple | `app/alerts.py`, `app/tasks.py`, `app/config.py` | 4 |
| 4 | No content in spans: remove the debug leak; refuse long strings at the setter | `app/otel.py`, `app/main.py` | 4 |
| 5 | The CI graph puts the eval gate before build and deploy; the gate reads its threshold from config | `.github/workflows/ci.yml`, `eval_gate.py` | 2 |
| | Memo, README and demo | this file, `MEMO.md` | 2 |

Each location is marked `TODO(TASK n)` in the code. When you are done,
`python -m pytest -q` must show **53 passed**. On the starter it shows 38 passed
and 15 failed. Do not edit `tests/`.

## 4. Decisions I made

TODO(you): three to six bullets, one per task where you made a real choice, with the
alternative you rejected.

## 5. What this does not do

- Metrics live in one process's memory. A real deployment exports the histogram to a
  metrics store and lets that store aggregate across instances.
- Alerts are computed on read. Nothing pages anyone; a real system wires
  `/alerts` (or the rule behind it) to an on-call tool.
- Groundedness is a cheap textual score, not a judge model. It measures citation
  discipline, not truth.

TODO(you): add anything your build still does not do.

## 6. AI assistance

TODO(you): which tools you used, for which parts, and one place you rejected or
corrected what the assistant produced.
