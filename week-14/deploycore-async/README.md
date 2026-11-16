# DeployCore

**Applied GenAI & Agentic AI Engineering Course - Async Background Jobs: Celery Patterns for AI Pipelines**

The long, expensive AI work - ingesting a corpus, embedding thousands of chunks,
running the nightly eval - taken off the request thread and put on a queue. (The
embedder is stubbed but still slow, so the shape of the problem is real even though
the bill is not.)
`POST /ingest` returns **202 Accepted with a job id in constant time** - it never
waits for the corpus, so 12 documents and 12,000 take the same response time; a worker
processes the corpus in the background; the client follows it with `GET /jobs/{id}`.
Retries, backoff, idempotency and a dead-letter queue are all real, and all
observable without installing anything.

Alongside the queue, this build serves the **observable answer path** an observability
system reads: `POST /ask` answers a question and returns a **real OpenTelemetry
trace** carrying the four signals' raw material. The `llm.chat` span holds `cost_usd`
(computed from token counts), `prompt.version`, `user_id`, `route` and the `gen_ai.*`
semantic-convention token attributes; `score_groundedness` holds the quality score;
the root `ask` span carries cost and groundedness together. Instrumented against the
OpenTelemetry standard, not a vendor SDK: `ConsoleSpanExporter` by default (spans
print to your terminal), OTLP → Jaeger when you want a waterfall.

## Patterns

| Pattern | Where it lives | Entry point |
|---|---|---|
| Enqueue and return `202` (never block the handler) | `app/queue.py` `submit`, `app/main.py` | `POST /ingest` |
| Poll the job: `queued → started → done / dead_letter` | `app/main.py` `job_status` | `GET /jobs/{id}` |
| Bounded retries + exponential backoff | `app/queue.py` `LocalQueue._run_once` | any corpus whose name contains `flaky` |
| Idempotency by stable `doc_id` upsert | `app/jobs.py` `upsert_doc` | any re-run |
| Poison message → dead-letter queue | `app/queue.py`, `app/celery_app.py` `JobTask.on_failure` | `corrupt-*` corpus |
| Monitoring: queue depth + dead letters | `app/main.py` `queue_stats` | `GET /queue/stats` |
| Nightly batch eval → **pass rate** | `app/tasks.py` `run_batch_eval` (scores with `app/scoring.py`, the same function `/ask` uses) | `POST /batch-eval` |
| Celery on Redis, same task bodies | `app/celery_app.py` | `celery -A app.celery_app worker` |
| **Cost-and-quality trace** (real OTel: `cost_usd` on `llm.chat`, groundedness on its own span) | `app/otel.py`, `app/main.py` `ask` | `POST /ask` |
| Provenance stamp (prompt + model + git sha) | `app/main.py` `version` | `GET /version` |

## 1. Project layout

```
DeployCore/
├── app/
│   ├── __init__.py
│   ├── config.py         ← typed Settings; queue backend, retry policy, OTel, failure toggles
│   ├── schemas.py        ← request/response shapes + the job lifecycle states + the trace shape
│   ├── llm.py            ← answer() calls the model; embed_batch is STUBBED (real call kept, commented)
│   ├── scoring.py        ← score_groundedness - used by BOTH /ask and the nightly eval
│   ├── otel.py           ← the REAL OpenTelemetry SDK: TracerProvider, exporters, the attribute split
│   ├── prompts/          ← system.txt + answer-v4.txt (the /ask prompt, selected by PROMPT_VERSION)
│   ├── tasks.py          ← the JOB BODIES: run_ingest, run_batch_eval (queue-agnostic)
│   ├── queue.py          ← the producer seam: LocalQueue (threads) | CeleryQueue (Redis)
│   ├── celery_app.py     ← the production path: Celery app, retry policy, dead-letter
│   └── main.py           ← FastAPI routes: the thin job handlers + the traced /ask
├── tests/
│   ├── __init__.py
│   ├── conftest.py       ← env stub: local queue, temp SQLite, tiny backoff
│   ├── test_endpoint.py  ← the 202/poll contract
│   ├── test_jobs.py      ← idempotency, durability, the lost-result failure
│   ├── test_queue.py     ← retry, backoff, dead-lettering, the blocking handler
│   ├── test_ask.py       ← /ask metrics + the cost-and-quality trace + /version
│   ├── test_otel.py      ← the trace is a real OTel tree; the semconv/CUSTOM split
│   ├── test_celery_app.py  ← the Celery config, asserted without a broker
│   └── test_no_committed_secrets.py
├── data/                 ← the SQLite result backend lands here (git-ignored)
├── docker-compose.yml    ← OPTIONAL: redis + api + worker (same image, two commands)
├── Dockerfile            ← one image, two roles
├── index.html            ← browser UI: enqueue, watch progress, read queue stats
├── week14_notebook.ipynb ← curl + requests walkthrough: the job lifecycle + the /ask trace
├── WebUI_ask_trace.png    ← /ask + the OTel span tree, each attribute badged
├── WebUI_ingest_job.png   ← POST /ingest → 202, then the job card reaching done
├── WebUI_batch_eval.png   ← the nightly eval finishing: pass_rate 1.00
├── WebUI_queue_stats.png  ← GET /queue/stats + the dead-letter a human must look at
├── pytest.ini                ← testpaths = tests; the `live` marker
├── tests_live/
│   ├── __init__.py
│   └── test_live_model.py    ← really calls the model; not collected by default
├── requirements.txt
├── .env.example
├── .dockerignore
├── .gitignore
└── README.md
```

There is **no `.env` in the repo** - it is git-ignored and you create it in §3.

This build has no `eval_gate.py` and no `.github/workflows/`: the CI pipeline is a
separate build's subject. What it keeps from the eval-first habit is `run_batch_eval` -
the nightly eval as a background job, producing a pass rate the observability layer
can alarm on.

## 2. What this app does

- Accepts an ingestion request and **returns a ticket, not a result**: `202` plus a
  `job_id` and the URL to poll. How fast that is depends on your broker, not on the
  corpus: a few milliseconds on a local Redis, up to a second or two if your broker is
  a hosted one on another continent (the handler waits for one publish round trip).
  The number that matters is that it does not grow with the work you just asked for.
- Runs chunk → embed → index in a worker, updating `progress` as it goes, so a UI can
  draw a real progress bar instead of a spinner that lies.
- **Retries transient failures** with exponential backoff, and **dead-letters** a
  poison message after `JOB_MAX_RETRIES` instead of retrying it forever.
- Stays **idempotent**: the job upserts by a stable `doc_id`, so a retry re-indexes
  nothing. Turn that off with `IDEMPOTENT_INGEST=false` and watch a corpus get
  double-ingested with nothing raising an error.
- Exposes the two production signals at `GET /queue/stats`: **queue depth** (a scaling
  signal) and **dead letters** (a correctness signal).
- Runs the same task bodies under Celery on Redis when you set `QUEUE_BACKEND=celery`.
- **Answers a question at `POST /ask`** and returns a **real OpenTelemetry trace** -
  the `ask → retrieve_context → llm.chat → score_groundedness` span tree. `llm.chat`
  carries `cost_usd`, `prompt.version`, `user_id`, `route` and the `gen_ai.*` token
  attributes; the quality score lives on `score_groundedness` (and on the root span).
  This is the cost-and-quality trace an observability system is designed around.
- Serves the provenance triple at `GET /version` (prompt version + model + git sha).
- **Does NOT** run an eval gate or ship a CI pipeline - that is a separate build.

## 3. Setup (5 min) - no Redis, no Docker

```bash
# macOS / Linux
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# --reload-dir app: watch the code, NOT data/jobs.db - otherwise every progress
# write restarts the server mid-job.
uvicorn app.main:app --reload --reload-dir app
```

```bat
:: Windows (cmd)
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
:: --reload-dir app: watch the code, NOT data/jobs.db
uvicorn app.main:app --reload --reload-dir app
```

Open `http://localhost:8000`. The health chip should read `Online · queue: local`.
(The screenshots in §4 were captured on the Celery path, so their chip reads
`queue: celery` - same UI, different backend.)

With `QUEUE_BACKEND=local` the worker pool is **threads inside this process** draining
a real `queue.Queue`, with the real retry policy and a durable SQLite result backend.
The producer/worker split, the 202, the polling, the backoff and the dead-letter queue
are all genuinely there. What it cannot give you is the thing a broker is *for*: a
queue that survives this process dying, and workers on other machines.

### The production path (needs Redis - Docker optional)

```bash
# Option A - Docker: brings up redis + api + worker
docker compose up

# Option B - no Docker: install Redis natively (Memurai or WSL on Windows), then
# run the two processes yourself. Note it is the SAME code, twice.
#
# Set QUEUE_BACKEND=celery in .env - it reaches BOTH processes, which is what you
# want. Do NOT use `set VAR=value` in bash: it silently sets a positional parameter
# and exits 0, so you end up on the LOCAL backend believing you are on Celery.
export QUEUE_BACKEND=celery        # bash;  Windows cmd: set QUEUE_BACKEND=celery
uvicorn app.main:app --reload --reload-dir app
celery -A app.celery_app worker --loglevel=info --pool=solo    # --pool=solo on Windows

# Optional: Flower, the Celery monitoring UI, on http://localhost:5555
pip install flower          # optional dashboard, not in requirements.txt
celery -A app.celery_app flower

# Optional: beat, which runs the nightly eval on a schedule
celery -A app.celery_app beat --loglevel=info
```

**Celery vs BackgroundTasks.** `BackgroundTasks` runs in the API process and
loses the work if that process restarts - fine for sending an email, useless here. Celery
brings scheduling, routing, configurable retries and multiple worker pools, which is
why it is what you meet in production. The rule of thumb: **pick the lightest tool
that survives a process restart.**

## 4. Try it out

Enqueue an ingestion - note how fast the response comes back:

```bash
curl -s -X POST http://localhost:8000/ingest -H "Content-Type: application/json" -d "{\"corpus\": \"runbooks\", \"documents\": 12}"
```

```json
{"job_id":"4866ab1fdcea","state":"queued","kind":"ingest","poll":"/jobs/4866ab1fdcea"}
```

Follow it (run this a few times and watch `progress` climb):

```bash
curl -s http://localhost:8000/jobs/4866ab1fdcea
```

The nightly eval, on demand (note the `pass_rate` in the result), and the monitoring view:

```bash
curl -s -X POST http://localhost:8000/batch-eval -H "Content-Type: application/json" -d "{\"sample\": 5}"
curl -s http://localhost:8000/queue/stats
curl -s http://localhost:8000/queue/dead-letters
```

Ask a question and read the cost-and-quality trace (the `llm.chat` span carries `cost_usd`
and the `gen_ai.*` token counts; the `score_groundedness` span carries the quality score,
and the root `ask` span carries both); watch the same spans print to the server
terminal via the `ConsoleSpanExporter`:

```bash
curl -s -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d "{\"question\": \"billing-api readiness is failing\", \"user_id\": \"u-42\"}"
curl -s http://localhost:8000/version
```

To render the same trace as a waterfall, set `OTEL_EXPORTER=otlp` and point
`OTEL_ENDPOINT` at a local Jaeger all-in-one (`docker run --rm -p 16686:16686 -p
4317:4317 jaegertracing/all-in-one`), then open `http://localhost:16686`.

### Notebook
`week14_notebook.ipynb` walks it all with `requests`: enqueue and watch the progress
climb, re-run the same corpus to see idempotency, drive a job into the dead-letter
queue, then `POST /ask` and read the cost-and-quality trace it returns.

### Browser UI
`index.html` is a single-file browser UI. The **Ask & trace** panel answers a question
and renders the OpenTelemetry span tree (each attribute badged `semconv` or `CUSTOM`);
below it, enqueue a corpus and watch the progress bar, and the **⚡ flaky** /
**☠ corrupt** buttons load the two corpora wired to fail so the retry and dead-letter
paths are one click each. The four states below are the ones the video shows.

**`/ask` - the cost-and-quality trace.** One request, four spans, every attribute
badged `SEMCONV` (the GenAI convention defines it) or `CUSTOM` (we invented it).
`cost_usd` is ours; the token counts are standard.

![/ask and its OpenTelemetry span tree](WebUI_ask_trace.png)

**`/ingest` - a ticket, not a result.** The 202 comes back with a job id while the
worker is still going; the card below tracks it to `done` without blocking the page.

![POST /ingest returning 202, then the job reaching done](WebUI_ingest_job.png)

**The nightly eval - the loop that watches the loop.** Same queue, same worker, and
it produces a pass rate in the shape the CI gate uses.

![the nightly batch eval finishing with pass_rate 1.00](WebUI_batch_eval.png)

**`/queue/stats` - the two numbers you watch.** `depth` climbing while workers are
idle is a scaling signal; `dead_letter` climbing is a correctness signal. Here one
corrupt job is parked for a human, exactly as intended.

![GET /queue/stats with one dead-lettered job](WebUI_queue_stats.png)

## 5. Failure modes - the three toggles

**Which process to restart.** Settings are read once at startup, and the three toggles
are read in *different processes*. On `QUEUE_BACKEND=local` the workers are threads
inside the API, so one restart covers everything - on Celery they are separate
processes and restarting the wrong one silently does nothing:

| Toggle | Read in | Restart |
|---|---|---|
| `INGEST_INLINE` | `submit()`, `app/queue.py` - the request handler | the **API** |
| `IDEMPOTENT_INGEST` | `run_ingest()`, `app/tasks.py` - the job body | the **worker** |
| `RESULT_BACKEND` | `get_store()`, `app/jobs.py` - both hold a store | **both** |


### a) A blocking call left on the request thread
Set `INGEST_INLINE=true` in `.env`, restart the **API**, and `POST /ingest` with a large
`documents` value. The handler now runs the whole corpus itself and the response only
comes back when the last document is indexed - the thirty-second rule, violated live.
In production the gateway kills it at 30 s with the work half-finished.
**Fix / revert:** `INGEST_INLINE=false` - enqueue it.

### b) A non-idempotent retry double-ingests
Set `IDEMPOTENT_INGEST=false`, restart the **worker**, and ingest `flaky-corpus`. It dies
halfway through the first attempt; the retry starts from the top and re-indexes
everything it had already indexed. Watch `indexed_documents` in `GET /queue/stats`
climb past the corpus size. Nothing errors - the index is just quietly wrong.
**Fix / revert:** `IDEMPOTENT_INGEST=true` - upsert by a stable `doc_id`.

### c) A finished job with nowhere to put its result
Set `RESULT_BACKEND=none`, restart **both**, and enqueue anything. The worker really runs and
really finishes; `GET /jobs/{id}` says `queued, 0%` forever, because nothing wrote the
outcome down. Producer + worker with no result backend is fire-and-forget, not an
async pipeline.
**Fix / revert:** `RESULT_BACKEND=sqlite`.

*(Bonus, and the one you will actually meet: ingest the corpus `corrupt-pdfs`. It
fails identically on every attempt, so after `JOB_MAX_RETRIES` it is dead-lettered
rather than retried forever - visible in `GET /queue/dead-letters`.)*

## 6. Run the tests

```bash
pytest -q
```

**34 passed** with no broker, no Redis and no Docker. A key must be *present* -
`OPENAI_API_KEY` has no default and settings validate at import, so collection fails
without one - but it is never called: copy `.env.example` to `.env` and the placeholder
is enough. The queue is real -
real threads, real retries, real backoff, a real dead-letter path and a real SQLite
result backend - but the OpenAI client is stubbed in `tests/conftest.py`, so the run
is free, offline and identical every time. That is what lets these tests assert exact
attempt counts and job states.

The checks that really call the models live in `tests_live/` and are **not** collected
by default. Run them deliberately, with a real key: `pytest tests_live -q`.
(`test_celery_app.py` is skipped if Celery is not installed; it is in
`requirements.txt`, so a clean install runs it.)

| Test file | Pins |
|---|---|
| `test_endpoint.py` | `202` returns a ticket not a result; the handler returns before the work finishes; poll to `done`; `422` before enqueue; `/queue/stats` |
| `test_jobs.py` | idempotent re-run indexes nothing new; a blind insert double-ingests; idempotency survives a restart; a failing body records why; `RESULT_BACKEND=none` loses the result |
| `test_queue.py` | a transient failure is retried then succeeds; the same retry without idempotency duplicates; a poison message is dead-lettered after `max_retries + 1` attempts; retries back off; `INGEST_INLINE=true` blocks |
| `test_ask.py` | `/ask` returns the metrics + span tree; `cost_usd` is positive and on the span; groundedness reads the answer text; `/version` triple |
| `test_otel.py` | the global provider is the real OTel SDK with a `ConsoleSpanExporter`; the four spans share one trace id with real parent-child links; every attribute is registered semconv-or-CUSTOM |
| `test_celery_app.py` | broker/backend from settings, `acks_late`, `prefetch=1`, bounded retries with backoff, the nightly eval is scheduled |
| `test_no_committed_secrets.py` | no live-format key or password-bearing URL in any shipped file (`.env` is excluded - it is yours, and git-ignored) |

## 7. Where this goes next

- **An observability architecture** around this. The `/ask` cost-and-quality trace here
  is the concrete seed it generalises - the collector, stores, dashboards and drift
  alerts that a fleet of these spans feeds. (In production OpenTelemetry also propagates
  the trace context into the worker process, so one trace covers the request, the
  enqueue and the worker's spans.)
- **A capstone** whose ingestion pipeline runs as a background job on exactly this
  pattern.

## 8. Design decisions

- **The default backend is local threads, not Redis.** A student who cannot run the
  package learns nothing about queues. The local backend is a real queue with real
  retries and a real result backend, and `QUEUE_BACKEND=celery` is one env var away
  when Redis is available. What the broker adds is stated plainly rather than faked.
- **The job bodies know nothing about the queue.** `app/tasks.py` takes a job id and
  does the work; both backends call the same functions. That is what makes "switch to
  Celery" a config change instead of a rewrite.
- **The queue owns the job's state, the job owns its progress and error.** A body that
  wrote `state="failed"` would make the poller flicker through a state the job is not
  in - it may be about to be retried. The body records *why*; the queue decides
  whether that means `retrying` or `dead_letter`.
- **`acks_late=True` in the Celery config is why idempotency is mandatory.** Acking
  after the work means a dying worker's message is redelivered - so every job must be
  safe to run twice, by construction rather than by luck.
- **Dead-letter, don't retry forever.** A corrupt PDF fails the same way on attempt
  one and attempt one thousand. Bounded retries with backoff for transient failures;
  quarantine for permanent ones.
- **The trace is instrumented against the standard, not a vendor SDK.** `app/otel.py`
  uses the real OpenTelemetry SDK - a `TracerProvider` with real spans and exporters -
  so the trace panel, the `ConsoleSpanExporter`, and an OTLP hop to Jaeger are all the
  same instrumentation. That portability is the whole build-vs-buy argument the case
  study makes.
- **`gen_ai.*` is `semconv`, `cost_usd` is `CUSTOM` - and the split is enforced.**
  The GenAI semantic conventions are still `Development`. There is no standard *cost*
  attribute, so `cost_usd` is ours. Quality is the other way round: the conventions do
  define evaluation attributes, so the groundedness score is emitted under
  `gen_ai.evaluation.name` and `gen_ai.evaluation.score.value` rather than a key we
  invented - and kept as `CUSTOM` on the root span as well, because that is what the UI
  badge reads. The rule is enforced both ways: `set_custom` raises on any key not in
  `CUSTOM_ATTRS`, and `set_semconv` raises on anything the conventions do not define,
  so you cannot quietly pass a custom attribute off as a standard one.
