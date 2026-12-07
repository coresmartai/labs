# CostGuard

**Applied GenAI & Agentic AI Engineering Course · FinOps, Prompt Caching, SLM Routing & Event-Driven Self-Healing**

> **What this builds:** CostGuard™ - task classifier → routing logic → cost measurement middleware → weekly report generator. Plus the SRE bot: webhook listener → LLM root-cause diagnosis → approval gate → execution.

CostGuard is two production systems in one small FastAPI service, built to fold onto an app you already have with **zero business-logic rewrite**:

1. **A cost-aware router** - classify a task, route it to the cheapest model that can do it, serve exact repeats from a local cache, and measure every dollar. The weekly report shows *measured* savings on real workload, never a promised percentage.
2. **An event-driven SRE bot** - a webhook-triggered agent that diagnoses an incident, proposes a scoped remediation, and then **pauses at a human approval gate** before anything with blast radius runs.

| System | Endpoints | Core files |
|---|---|---|
| **Cost router** | `POST /route` · `GET /report` (last 7 days) · `X-CostGuard-Cost-USD` on every billed response (the middleware) | `classifier.py` · `router.py` · `cache.py` · `cost.py` · `budget.py` · the middleware in `main.py` |
| **SRE bot** | `POST /webhook/alert` (signed → **202**) · `GET /actions` · `GET /actions/{id}` · `POST /approve` · `POST /undo` (bearer + on-call email) | `sre.py` · `security.py` · `oncall.py` · `store.py` · `queue.py` |

---

## Project layout

```
/
├── app/
│   ├── __init__.py
│   ├── config.py        <- typed settings: THREE tier model pins + the price list by model id + thresholds + secrets + caps
│   ├── schemas.py       <- Pydantic contracts for both systems (TaskComplexity, RouteResponse, CostReport, Alert, PendingAction…)
│   ├── llm.py           <- thin OpenAI wrapper: complete() (router) + diagnose() (SRE LLM root-cause), 30 s timeout, no retries
│   ├── classifier.py    <- deterministic task-complexity classifier (whole-word cues in every inflected form - the routing key)
│   ├── router.py        <- classify → route-up safety valve → tier/model → cost ceiling → local cache → measure
│   ├── cache.py         <- exact-match LOCAL response cache: a hit makes no model call and costs $0
│   ├── cost.py          <- cost ledger + per-request meter + weekly report (last 7 days, actual vs all-frontier)
│   ├── budget.py        <- the two caps: max_iterations=8 + cost_ceiling_usd=0.05 (input counted with tiktoken), both ENFORCED
│   ├── security.py      <- HMAC webhook verification (constant-time, over bytes) + approver bearer auth → 401
│   ├── oncall.py        <- the on-call roster check: who may approve or undo (403 if not on call) - a stand-in for a schedule API
│   ├── store.py         <- SQLite persistence for PendingAction (one OPEN action per fingerprint) - the pause survives a restart
│   ├── queue.py         <- the queue seam: enqueue() / fetch() - transport only  (see "Deliberate simplifications")
│   ├── sre.py           <- SRE bot: accept → diagnose → propose → approval gate → execute (→ undo), plus startup recovery
│   └── main.py          <- FastAPI app + CORS + cost middleware + body-size limit + GET / + /health + /readme + the routes
├── tests/
│   ├── __init__.py
│   ├── conftest.py      <- autouse fixture: stub key, its own temp SQLite file (removed after the run), reset cache/ledger/queue/store each test
│   └── test_endpoint.py <- 135 smoke + contract tests (no key, no network, no GPU)
├── data/
│   ├── routing_eval_set.json    <- 10-case frozen routing set (task → expected tier)
│   ├── alert_replay_set.json    <- 3 recorded alert payloads (latency · errors · backlog) - the replay regression set
│   └── tiktoken/                <- the o200k_base vocabulary tiktoken needs, shipped so the cost ceiling never downloads it
├── index.html           <- browser UI (served at GET /)
├── eval_run.py          <- routing gate: routed vs all-frontier on a stub model; exits non-zero on a routing or cost regression
├── week16_notebook.ipynb <- curl + Python-requests walkthrough of every API endpoint (incl. signing an alert)
├── requirements.txt
├── pytest.ini           <- quiet run (-p no:warnings) + the pytest-asyncio loop scope (pytest-asyncio warns on every run while it is unset)
├── WebUI_cost_router.png  <- the Cost Router tab after a session (see §5)
├── WebUI_sre_bot.png      <- the SRE Bot tab: an action executed, then undone (see §5)
├── .env.example         <- copy this to .env and fill in your own key; never commit the .env you make
├── .gitignore           <- ignores .env and the SQLite files
└── README.md            <- you are here
```

---

## 1. What this app does

- **Routes** a task to one of three tiers → `POST /route`. A deterministic classifier picks *simple / medium / complex*; the router maps that to the SLM, the mid model, or the frontier model, checks the cost ceiling, serves an exact repeat from the local cache, and returns the answer **plus what it cost and what it would have cost on the frontier**.
- **Meters** every request → the **cost measurement middleware** stamps `X-CostGuard-Cost-USD` on any response whose request recorded a model call - what it bought, `0.000000` for a local cache hit. Every call the ledger records while the request runs lands in that request's meter, so an endpoint is priced without a line of its own code changing.
- **Reports** the week → `GET /report`: for the last `report_window_days` (7), the routed spend, the all-frontier / no-cache baseline, the measured delta, local and provider cache hits, the SRE bot's diagnosis spend on its own line, and the total - with `period_start` / `period_end` so the window is on the page.
- **Ingests alerts** → `POST /webhook/alert`: **verifies an HMAC signature** (bad or missing → **401**), validates the payload (signed but malformed, over-long, blank or not UTF-8 → **422**, never a 500), **acks with 202 Accepted**, and hands the diagnosis to a background job. The 202 body is a receipt - `{action_id, fingerprint, status, duplicate}` - not the diagnosis. While an incident is open, a repeat of its alert is a duplicate and gets the open action back (escalated if the repeat is more severe); once it is decided, the same alert opens a new action.
- **Serves the paused action** → `GET /actions/{action_id}`: what the UI polls once the diagnosis lands (`accepted` → `pending`). `GET /actions` is the whole audit trail, in arrival order.
- **Resumes on a human decision** → `POST /approve`: **requires `Authorization: Bearer <APPROVE_TOKEN>`** (missing/bad → **401**) **and an approver email on the on-call roster** (otherwise → **403**), recorded as `decided_by`. `approve` must be a JSON `true` or `false` - `"yes"` or `1` is a **422**, never a yes. Approve executes the remediation, reject stops it, an unknown id is a **404**, and approving an action whose diagnosis has not landed yet is a **409**. Idempotent once decided: of any number of concurrent approvals, exactly one executes. A remediation that raises goes to `execution_failed`, and approving it again is the retry.
- **Reverses where it can** → `POST /undo` (same bearer + on-call check): every proposal says how it is reversed - an exact **undo**, a **compensating** action, or **none** (one-way). Undo runs the reversal of an executed action (`undone`, recorded as `undone_by`); a one-way or not-yet-executed action is a **409**, and a reversal that fails leaves the action `executed` with the error in its result.
- **Persists the pause** → the `PendingAction` is a row in **SQLite** (the file `DB_PATH` names). Kill the process between the pause and the approval and the incident is still there. At startup the app also recovers what a dead process left half-done: an alert whose diagnosis was still queued is diagnosed again, and a run cut off mid-way becomes `execution_failed` for a human to check.
- **Caps the spend** → `cost_ceiling_usd = 0.05` per request (a routed task, or one alert's diagnosis attempts together) and `max_iterations = 8` per diagnosis, both enforced in `app/budget.py`, both surfaced on `/health`. The ceiling counts the request's input tokens with the model's tokenizer and adds the full completion budget, so an oversized task is a **413** *before* any spend; a diagnoser that never returns a usable answer is stopped after 8 attempts and the action is marked `diagnosis_failed`. Every model call also has a **30 s timeout** on connecting, sending and every read, with no automatic retries (`/route` answers **504**). A request body over 1 MiB is a **413** before it is read (**411** if it declares no length).
- Serves a **browser UI** at `GET /` and this README at `GET /readme`.

Live root-cause diagnosis is **LLM-backed** (`app/llm.py:diagnose`, wired into the webhook path); the tests and the replay set use a **deterministic rule engine** instead so they stay key-free and reproducible, and the live path falls back to that same rule engine when the model cannot be reached, the alert's diagnosis reaches the cost ceiling, or the diagnoser itself fails. It does **not** run a real message broker (see **Deliberate simplifications** below) or execute real infrastructure changes (remediation and undo are simulated). Those are extensions you can add later.

---

## 2. Setup (5 min)

> Requirements: Windows 10 or 11, Python 3.10+ and an OpenAI API key. The app needs `OPENAI_API_KEY` and `DB_PATH` set to boot; `/route` and the live SRE diagnosis call the model. The tests and the eval gate need no key and make no network calls.

Every command in this README is for the Windows **Command Prompt** (`cmd.exe`), which ships `curl` on Windows 10 and 11. (In PowerShell, `curl` is a different command - use Command Prompt.)

```bat
REM 1. Create and activate a venv
python -m venv .venv
.venv\Scripts\activate

REM 2. Install dependencies
pip install -r requirements.txt

REM 3. Copy the env file, then open .env and set OPENAI_API_KEY=sk-...
REM    (DB_PATH and the model pins are already set in the example)
copy .env.example .env

REM 4. Start the server  (--reload-dir app keeps the watcher on the source tree only)
uvicorn app.main:app --reload --reload-dir app
REM    then open http://localhost:8000
```

At startup the app logs a warning for any tier pin that is missing from the price list (see `app/config.py` below), and for the webhook secret and the approver token while either is still the shipped dev value.

---

## 3. File-by-file walkthrough

### `app/config.py` - Settings
Pydantic-settings loaded once via `@lru_cache(maxsize=1)`. Pins **three** dated models - `small_model` (nano, SIMPLE tier), `medium_model` (mini, MEDIUM tier), `large_model` (frontier, COMPLEX tier) - never `-latest`. Holds the vendor's **price list keyed by model id**, in $ per 1M tokens, with input, cached input and output priced separately:

| Model | Input | Cached input | Output |
|---|---|---|---|
| `gpt-5.4-nano-2026-03-17` | $0.20 | $0.02 | $1.25 |
| `gpt-5.4-mini-2026-03-17` | $0.75 | $0.075 | $4.50 |
| `gpt-5.4-2026-03-05` | $2.50 | $0.25 | $15.00 |

Output costs about 6x input (6.25x on nano, 6x on mini and the frontier) and cached input is a tenth of input, so a single blended rate would hide the thing that matters most. Every call is billed by the id of the model that served it, never by its tier label. An id **missing from the list is billed at the most expensive listed price** and logged - once at startup for every tier pin, and again whenever one of its calls is priced - so a silent re-pin shows up as vanished savings. That is a floor, not a guarantee: a model pricier than everything on the list is under-billed until you add it. These are the GPT-5.4 snapshot prices, and the pinned GPT-5.4 models carry no extra charge for writing to the provider's prompt cache (that 1.25× charge starts with GPT-5.6). gpt-5.4 is priced higher past 272K input tokens; these are the under-272K prices, which covers every call here (the ceiling refuses a routed request long before that, and alert fields are length-capped).

Also here: the classifier thresholds (`simple_max_chars`, `complex_min_chars`, `route_up_threshold`), `cache_enabled`, `approval_required`, `use_llm_diagnosis`, the model-call timeout `model_timeout_s` (30), `report_window_days` (7), the webhook secret (must be non-empty), the approver token (must be an RFC 6750 bearer token - the only characters a client can send in `Authorization: Bearer`), the on-call roster, the eval gate's two floors (`routing_quality_floor` 0.90, `routing_savings_floor` 0.40) and `max_body_bytes` (1 MiB). **`db_path` has no default**: a missing `DB_PATH` fails at startup instead of quietly writing a database somewhere unexpected.

### `app/schemas.py` - Contracts
`TaskComplexity` is the three-tier enum (the classifier's output space). `RouteResponse` carries the audit trail for every call: tier, model, `cache` (`none` | `local` | `provider`), `prompt_tokens`, `completion_tokens`, `cached_tokens`, `reasoning_tokens`, `finish_reason` (`length` when the answer was cut at the output cap), `cost_usd`, `baseline_cost_usd`, `saved_usd`. `CostReport` is the weekly roll-up. On the SRE side, `Alert` is the webhook payload (severity constrained to `low|medium|high|critical`, every field length-capped, `service` and `description` - like the router's `task` - needing at least one character that is not whitespace), `RemediationProposal` names its `reversibility` (`undo` | `compensating` | `none`) and `undo_action`, and `PendingAction` bundles the diagnosis, proposal, status, `fingerprint`, `result`, `decided_by` and `undone_by`. `Diagnosis.diagnosed_by` says which engine answered (`llm`, or `rules` - the default and the live fallback), and the UI card shows it. `ApprovalDecision.approve` is a strict boolean, and action ids and approver emails are length-bounded like every other input.

### `app/llm.py` - The provider seam
`complete()` is the router's single-turn call; `diagnose()` is the SRE bot's root-cause call, asked for JSON and parsed into a `Diagnosis` - a reply that is not JSON, or whose `likely_cause` is not text (JSON allows a `null` or a number there), is unusable and asked again. Both keep **every token count the API reports** - prompt, completion, the input the provider's prompt cache covered (`prompt_tokens_details.cached_tokens`), the reasoning tokens (`completion_tokens_details.reasoning_tokens`, already inside the completion count) and the raw `usage` object. Every call has a **30 s timeout** (`model_timeout_s`) on connecting, sending and every read, and **no automatic retries**: a model that sends nothing back for 30 s is cut off - the client closes the connection and the call raises `ModelTimeout` (`/route` → **504**; a diagnosis falls back to the rule engine). It is not a stopwatch on the whole call: a server that keeps sending a trickle of bytes keeps it alive. Closing the connection stops CostGuard waiting, not necessarily the provider generating: a cut-off non-streaming request may still run to completion and be billed in full, and that spend never reaches the ledger, because no usage comes back. The client is opened with `with` for each call, so its connection pool is closed as soon as the call returns or fails. Any other provider failure - a bad key, a rate limit, the network, a 5xx - raises `ModelError` (`/route` → **502**), so a bug in CostGuard itself is never reported as a model failure. `complete()` also keeps `finish_reason`, so an answer cut at the 512-token output cap is marked `length` rather than passed off as complete - and, like any answer that comes back, it is billed into the ledger from its usage. Each diagnosis attempt is billed to the ledger the moment its reply arrives, before it is parsed - an unusable reply was still paid for - and before each attempt the cost ceiling checks what this alert's earlier attempts already cost plus this attempt's worst case.

### `app/classifier.py` - The routing key
`classify(task)` is pure Python - no LLM, no network - so routing is free and reproducible; it is a starting point, not the last word (its limits, and the model-based options, are in §7b). Priority order: a **reasoning cue** with no simple-task cue (or length > `complex_min_chars`) → COMPLEX; **both kinds of cue** → MEDIUM (0.6), the hedge; a **simple-task cue** → SIMPLE; short-but-unclear → SIMPLE at *low confidence* (0.55) so the router can bump it; everything else → MEDIUM. Cues match as **whole words in every inflected form**: "analyze" also matches "analyzes", "analyzed" and "analyzing", "debug" matches "debugging", "plan" matches "planned", "label" matches "labeled" and "labelled". The forms are generated once, at import, from **LemmInflect**'s English dictionary (its rule-based forms for a word it does not list, such as "refactor"). It is an inflector, not a stemmer: a stemmer cuts "reasonable" down to "reason" and "formation" to "format" - exactly the false match a whole word exists to avoid. So "reason" does not fire inside "reasonable", and "format" does not fire inside "information" or "formation". Hyphenated, slashed and British spellings are cues of their own ("step-by-step", "root-cause", "yes/no", "one-word", "capitalise"). The limit to know: keyword routing cannot tell a cue's verb sense from its noun sense. "Extract the **plan** name" carries a reasoning cue next to a simple one, and a keyword cannot say which is meant, so a task with both goes to the middle tier - not the frontier at full price, not the SLM on a guess. That hedge cuts both ways: "Analyze the outage and format the findings as a table" is real reasoning, and it gets the mid model too. A noun cue with no simple cue beside it ("What is our **plan** for Friday?") still goes to the frontier. The route-up valve cannot catch either (it only ever routes up); the frozen eval set and the measured report are what show it, and a model-based classifier is the next step when it matters (§7b). (LemmInflect needs numpy, and imports spaCy if it is installed, which adds a few seconds to startup on such a machine.)

### `app/router.py` - Classify → route → guard → cache → measure
`route(task, generate, force_tier=None)`. The **route-up safety valve**: if confidence < `route_up_threshold` (0.60), bump one tier - a wrong cheap answer costs more than a right expensive one. Then the tier's pinned model, then the **cost ceiling** (it needs the model to price the call, and it prices everything the call sends - the wrapper's system message and the prompt), then the local cache, `generate` on a miss, a ledger record, and the measured cost alongside the frontier counterfactual. The prompt is built stable-prefix-first - the shape provider prefix caching needs. `force_tier` takes the complexity name (`simple` | `medium` | `complex`) and is validated before routing (a bad value is a **400** that names the valid values); the response's `tier` is the model tier (`small` | `medium` | `large`). `generate` is injected so it is testable with no network.

### `app/cache.py` - The local response cache
Two different caches, and only one of them is ever free. This one is a process-level exact-match cache keyed on `(model, prompt)`. A hit returns the stored answer and **makes no model call**, so it costs **$0** and the ledger records it as `cache="local"` - but only a byte-identical request hits; one changed character is a miss. It is a different thing from the **provider's prompt cache**, which works inside a real call: OpenAI caches a repeated prompt *prefix* automatically and bills those input tokens at the cached-input price, while the rest of the input and all of the output are billed in full. The response reports how many input tokens that covered (`cached_tokens`), the ledger bills from that number, and records the call as `cache="provider"`. A provider cache hit needs a long enough prefix - 1,024 tokens from GPT-5.6 on; for earlier models, including the pinned GPT-5.4 ones, the minimum varies with request settings - so the short demo prompts here will not show one. The provider's prompt cache is the one that is discounted, never free - the output is always billed again; the local cache is different because it skips the call entirely. Two levers, two prices: the local cache makes an identical repeat free, the provider cache makes a shared prefix cheaper, and neither touches the output of a call that actually runs - which is why routing is still the bigger lever.

### `app/cost.py` - The FinOps backbone
The ledger records every model call - the router's and the SRE bot's diagnoses (`kind`) - with the tier, the model, `prompt_tokens`, `completion_tokens`, `cached_tokens`, `reasoning_tokens`, `cache`, the cost, the raw `usage` and the time. `cost_of()` is `fresh input × input price + cached input × cached-input price + output × output price`. `report()` rolls up the last `report_window_days` (7): for routed requests, `total_cost_usd`, the all-frontier `baseline_cost_usd`, `saved_usd`, `saved_pct`, `local_cache_hits`, `local_cache_hit_rate`, `provider_cache_hits`, `provider_cached_tokens` and `by_tier`; then `diagnosis_calls` and `diagnosis_cost_usd` on their own line (diagnosis runs on the frontier by design, so it has no cheaper counterfactual to save against), and `total_spend_usd` for everything. All **measured** from real records. Every record also lands in `metered_request()`, the per-request meter the middleware reads. In production these are OpenTelemetry span attributes aggregated in the collector.

### `app/budget.py` - The two caps, both enforced
`guard_cost(messages, model)` prices the call **before it is made** and raises `BudgetExceeded` if its worst case is over `cost_ceiling_usd` (0.05). Why before, when every response reports its exact `usage`? Because the usage arrives *after* the call, when the money is spent. The worst case is counted, not guessed: the input tokens with **`tiktoken`'s `o200k_base`** encoding (its count matched the input all three GPT-5.4 pins billed for the router's messages exactly) plus a 16-token allowance for chat framing (10 measured, on the router's call and on a diagnosis call alike), plus the full 512-token completion budget - which the provider enforces, reasoning tokens included, because `llm.complete()` sends exactly that `max_completion_tokens`. A characters-per-token guess is fine for English and badly wrong for dense text - a hex or base64 log dump, CJK, emoji - which is exactly what a runaway request carries. The vocabulary file ships in `data/tiktoken/`, so counting never downloads anything. `router.route()` calls the guard **after the tier is chosen and before the cache lookup and `generate()`**, so an oversized request is rejected before a single token is bought and **nothing lands in the ledger** (surfaced as a **413**). An alert's diagnosis is one request too: `llm.diagnose()` passes the guard before every attempt with what the alert's earlier attempts already cost (`already_spent`, read from the job's own meter) and a 300-token completion budget, so all of an alert's attempts together stay under $0.05 - past it, the job falls back to the rule engine. `IterationBudget.step()` is the other half: the background diagnosis job re-asks a diagnoser that replies with an unusable diagnosis, one step per attempt, and at `max_iterations` (8) the action is marked `diagnosis_failed`, not left burning money. Both numbers appear on `/health`.

### `app/security.py` - The two locks
`verify_webhook(raw_body, header)` recomputes an HMAC-SHA256 over the **raw bytes** with `WEBHOOK_SECRET` and compares with **`hmac.compare_digest`** - a constant-time compare, never `==`, because a plain compare returns early on the first differing byte and leaks the signature through response timing. Both sides are compared as bytes: `compare_digest` refuses a non-ASCII `str`, and a header can carry any byte, so a non-ASCII signature is simply wrong (401), not a crash. Missing, malformed or mismatched → **401**. `verify_approver(authorization)` does the same for `Authorization: Bearer <APPROVE_TOKEN>` on `/approve` and `/undo` → **401**. Sign the raw body, never a re-serialised dict: re-encoding JSON changes key order and whitespace and the signature stops matching for reasons that have nothing to do with security. The shape is the one GitHub (`X-Hub-Signature-256: sha256=<hex>`) and PagerDuty (`X-PagerDuty-Signature: v1=<hex>`) use; Stripe signs `timestamp.body` instead, so a receiver can reject a captured delivery replayed later - this build has no replay window.

### `app/oncall.py` - Who decided
The bearer token proves the caller holds the approver credential; it does not say which person pressed the button. So the approver names themselves by email, and `verify_on_call()` checks it against the on-call roster (`ONCALL_ROSTER`, default `oncall@example.com`) - a stand-in for a schedule service such as PagerDuty's or Opsgenie's on-call API. Off the roster, missing or not an email → **403** `not_on_call`. The email is recorded on the action as `decided_by` / `undone_by`.

### `app/store.py` - The pause, made durable (SQLite)
One table, `pending_actions`, and a **partial unique index**: a fingerprint is unique among **open** actions (`accepted`, `pending`, `approved`, `execution_failed`), enforced by the database, not by a Python check two concurrent requests can race past. `create()` is the only INSERT, and its `ON CONFLICT … DO NOTHING` against that index is the dedupe decision: of any number of concurrent deliveries of one alert, exactly one creates the action and the rest get it back as a duplicate (an expected event under a flapping monitor, never a 500). Every later state change goes through `update()`: one transaction that reads the action, applies the change and writes it back, opened with `BEGIN IMMEDIATE` so SQLite's write lock is held from the read to the write. No other thread or process can change the row in between, which is what makes an approval or an undo run exactly once (8 processes racing one claim on one file: one wins - checked by hand; the suite itself runs in one process), and why an escalation landing during a diagnosis is never overwritten. Stdlib `sqlite3`, no ORM; one connection with `check_same_thread=False` (the background job runs off the request thread) and one lock around every statement, including opening the connection (moving the store to a new path closes the old connection). A pool of connections would add moving parts without adding write throughput, because SQLite allows one writer at a time per database file. In production this is the same table against Postgres.

### `app/queue.py` - The seam
`enqueue()` / `fetch()`, and nothing else - this module is the **transport**, never the state. **The thing behind it is an in-memory Python list** - see **Deliberate simplifications** below, which says exactly what that costs you.

### `app/sre.py` - The event-driven bot + approval gate
`accept_alert(alert)` is the 202 half: fingerprint (a hash of the service and the description, JSON-encoded as a pair so that a separator character inside either field can never make two different incidents collide - service `a|b` + `c` and service `a` + `b|c` stay distinct; severity is left out on purpose, because an escalation is the same incident), dedupe against open actions, write an `accepted` row, enqueue the job. A more severe repeat raises the open action's severity and re-rates its blast radius while a human still has to decide it - at the gate, or waiting for a retry. `run_diagnosis_job(diagnose_fn)` is the background half: it takes one job off the queue, diagnoses the root cause (the live path injects the **LLM** diagnoser, `app/llm.py:diagnose`; the default is the deterministic `rule_diagnose`) **inside an `IterationBudget`** - a reply that is not a usable diagnosis (`UnusableDiagnosis`) is asked again, up to `max_iterations` attempts, then the action is `diagnosis_failed` - and proposes a scoped remediation from the alert's category (matched as whole words in the description, a named cause before a symptom - "disk full, writes erroring" is the disk, not a bad deploy, and "connection pool exhausted, queries timing out" is the pool, not load; the broad words are qualified - "connection pool", "disk volume" - so a thread pool, a busy database or a jump in request volume does not fire the pool or disk remediation), rated for blast radius and how it is reversed. It saves the action as `pending` - at the gate. **Nothing executes there.**

| Status | Reached by | Next |
|---|---|---|
| `accepted` | `accept_alert()` | `pending`, or `diagnosis_failed` at the iteration cap |
| `pending` | the diagnosis job | `approved`, or `rejected` |
| `approved` | `decide()` claiming the run (or the bot itself when `approval_required` is off) | `executed`, or `execution_failed` |
| `executed` | the run succeeded | `undone` via `undo()`, where a reversal exists |
| `execution_failed` | the run raised, or a restart cut it off | approve again (the retry) or reject; still open for dedupe |
| `rejected` / `undone` / `diagnosis_failed` | a decision, an undo, the cap | closed - the same alert opens a new action |

`diagnosis_failed` is the diagnosis giving up before there was anything to approve; an approved run that fails is `execution_failed`, still open for a human.

`decide(id, approve, approver)` claims the decision with one atomic transition; an action that is not at the gate - still `accepted`, or `diagnosis_failed` - raises `Conflict` → **409**; already-decided actions are a no-op. `undo(id, approver)` runs the proposal's `undo_action` once (**409** if one-way or not executed); a reversal that raises leaves the action `executed`, with the error in its result. With `approval_required` off, the job claims `approved` itself before it runs the remediation, exactly as `decide()` does, so a human approve landing at the same moment cannot run it twice. At startup, `recover_interrupted()` re-queues every `accepted` action (its job died with the in-memory queue) and turns every `approved` one into `execution_failed`: the run was cut off and nobody knows whether it happened, so a human checks before approving a retry. That assumes one process serves the database. `handle_alert()` runs both halves synchronously and returns the action it was handed - it is the path the tests and the replay set use.

### `app/main.py` - FastAPI routes
Thin handlers, behind the **cost measurement middleware**: `cost_measurement` opens a meter per request (`metered_request()` in `cost.py`), every ledger record made while the request runs lands in it, and the total goes out as `X-CostGuard-Cost-USD` on any response whose request recorded a model call - `0.000000` for a local cache hit (exposed through CORS). Concurrent requests each see only their own meter. A second middleware refuses a request body over `max_body_bytes` (1 MiB) with a **413** before reading it, and one that declares no length (chunked) with a **411**. Request-validation errors are **422**s that name the field and the problem but never echo the value back - FastAPI's default echoes it, and a value that cannot be encoded as UTF-8 (a lone surrogate escaped in the JSON) would turn that 422 into a 500. The startup hook runs the restart recovery. The diagnosis runs after the 202 has gone, so its spend is in the ledger and `/report`, not on a header. `/health` reports all three tier pins plus `cache_enabled` / `approval_required` / `max_iterations` / `cost_ceiling_usd`. `/route` wires `llm.complete` as the `generate` adapter (**400** on a bad `force_tier`, **413** on the cost ceiling, **504** on the model timeout, **502** when the provider refuses or fails the call - a generic `{"error": "model_call_failed"}`, because the provider's own text can name the key, and stays in the log; anything else is a bug and surfaces as a 500, never blamed on the model). `/report` returns the weekly report. `/webhook/alert` **verifies the signature (401), validates the raw body (422), returns 202, and hands the diagnosis to `BackgroundTasks`** - passing the LLM diagnoser (`_diagnose`, LLM with a rule-engine fallback when the model cannot be reached, the alert's diagnosis reaches the ceiling, or the diagnoser itself fails - logged with its traceback, so a bug is never mistaken for an outage) when `use_llm_diagnosis` is set. Because the handler parses the raw bytes itself - which is what keeps the signature honest - the 422 is raised here rather than by FastAPI's request-validation layer. `/actions`, `/actions/{id}` (404 on unknown id), `/approve` and `/undo` (**401** without a bearer token, **403** off the on-call roster, 404 unknown id, **409** if the action is not in a state that allows it).

### `index.html` - Browser UI
Two apps, two tabs: the switch at the top of the left panel picks **⚖️ Cost Router** (task input that grows with the task, auto-route + force-tier buttons, weekly report) or **🚨 SRE Bot** (alert form, fire webhook, approver-token and approver-email fields, approve/reject, retry after a failed run, and undo inline). Each tab has its own Output pane - **✕ Clear** empties only the one in view - while the health chip and the Logs pane are shared, because both apps are one server. Health chip shows all three pins. Every call goes to the one URL set at the top of the page script, `const API = 'http://localhost:8000';` - the address the run command above serves; point that line elsewhere to follow the server. **📟 Fire Webhook Alert** signs the raw body **in the browser** (HMAC-SHA256 via Web Crypto, keyed on the *Webhook secret* field), posts the signed alert, gets a **202**, and then polls `GET /actions/{id}` (for up to 250 s - the job's worst case is 8 attempts, each cut off once the model sends nothing for 30 s; most land in seconds) until the diagnosis lands - the sender signs, exactly as a real monitor would, and the server only verifies.

### `week16_notebook.ipynb` - API notebook
`curl` + Python-`requests` for every API endpoint - `/undo` and the `GET /actions` audit trail included - and the API failure modes: 401 unsigned webhook, 422 invalid severity, 401 missing bearer, 404 unknown action, and 409 approving before the diagnosis lands (run in-process, because on a live server the diagnosis lands too fast to race). §9 reproduces the three failure modes in §6 below.

---

## 4. Try it out

### a) Health check
```bat
curl -s http://localhost:8000/health
REM {"status":"ok","model":"gpt-5.4-2026-03-05","models":{"small":"gpt-5.4-nano-2026-03-17","medium":"gpt-5.4-mini-2026-03-17","large":"gpt-5.4-2026-03-05"},"cache_enabled":true,"approval_required":true,"max_iterations":8,"cost_ceiling_usd":0.05}
```

### b) Route a simple task (goes to the SLM)
```bat
curl -s -X POST http://localhost:8000/route -H "Content-Type: application/json" -d "{\"task\":\"Classify this ticket: bug or feature? the app crashes on login.\"}"
REM -> tier "small", model gpt-5.4-nano-..., cache "none", cost_usd small, saved_usd shows the frontier delta
```
Add `-i` to see the middleware's `X-CostGuard-Cost-USD` header - the same number as `cost_usd`. Send the same request again: `cache` is `"local"` and `cost_usd` is `0` - no model call was made.

### c) Route a complex task (goes to the frontier)
```bat
curl -s -X POST http://localhost:8000/route -H "Content-Type: application/json" -d "{\"task\":\"Analyze the root cause of the auth latency spikes and propose a plan.\"}"
REM -> tier "large"
```

### d) Weekly cost report
```bat
curl -s http://localhost:8000/report
REM -> window_days (7), period_start / period_end, total_requests, total_cost_usd vs baseline_cost_usd,
REM    saved_usd, saved_pct, local_cache_hits, local_cache_hit_rate, provider_cache_hits,
REM    provider_cached_tokens, by_tier, diagnosis_calls, diagnosis_cost_usd, total_spend_usd
```

### e) Fire a **signed** alert, then approve it with a **token** and an on-call email

The webhook is HMAC-signed over the raw body, so the body goes in a file: Python signs those exact bytes with the secret, and curl sends that same file.

```bat
REM The body, the signature over its bytes, and the signed POST
echo {"service":"auth-service","severity":"high","description":"p95 latency spiked over 400ms"}> alert.json
python -c "import hmac, hashlib; print('sha256=' + hmac.new(b'dev-webhook-secret', open('alert.json', 'rb').read(), hashlib.sha256).hexdigest())" > sig.txt
set /p SIG=<sig.txt
curl -s -X POST http://localhost:8000/webhook/alert -H "Content-Type: application/json" -H "X-CostGuard-Signature: %SIG%" --data-binary @alert.json
REM 202 Accepted -> {"action_id":"...","fingerprint":"...","status":"accepted","duplicate":false}

REM The diagnosis lands a beat later, off the request thread. Put the action_id from the 202 in ID, then poll:
set ID=the-action_id-from-the-202
curl -s http://localhost:8000/actions/%ID%
REM -> {"status":"pending","diagnosis":{...},"proposal":{"action":"Scale out auth-service by one replica",
REM     "reversibility":"undo","undo_action":"Scale in auth-service by one replica",...}}

REM Approve it - the route wants a bearer token and an on-call approver:
curl -s -X POST http://localhost:8000/approve -H "Content-Type: application/json" -H "Authorization: Bearer dev-approver-token" -d "{\"action_id\":\"%ID%\",\"approve\":true,\"approver\":\"oncall@example.com\"}"
REM -> status "executed", result set, decided_by "oncall@example.com"

REM And reverse it - same token, same roster:
curl -s -X POST http://localhost:8000/undo -H "Content-Type: application/json" -H "Authorization: Bearer dev-approver-token" -d "{\"action_id\":\"%ID%\",\"approver\":\"oncall@example.com\"}"
REM -> status "undone", undone_by "oncall@example.com"
```

Unsigned, or signed with the wrong secret → **401**. Signed but malformed (`"severity":"apocalyptic"`) → **422**. No bearer token on `/approve` → **401**; an approver not on the roster → **403**. Approving an action that is still `accepted` → **409**. A blank task or alert field → **422**; a body over 1 MiB → **413**. (`week16_notebook.ipynb` does the same thing in Python, `hmac` included.)

---

## 5. Screenshots

Two frames of the browser UI, one per tab, from a session against the real model - your ids, tokens and dollar figures will differ.

### Cost Router - `WebUI_cost_router.png`

![The Cost Router tab: weekly cost report and a local cache hit](WebUI_cost_router.png)

- The header health chip reading **Online**, with all three model pins, and the tab switch with **⚖️ Cost Router** selected.
- The task box holding the *Simple: classify* task, the preset pills, **🚦 Route (auto-classify)**, the three **Force** buttons and **📊 Weekly Cost Report**.
- **Output · Cost Router**, newest first:
  - The **weekly cost report card** after 7 requests: `by tier` small 5 · medium 1 · large 1, actual spend vs the all-frontier baseline, **saved 81.9%**, **4 local cache hits (rate 0.571) at $0 each**, no provider-cache calls, no diagnosis spend on this tab's traffic.
  - A **route card** with the `small` / `simple` / **local cache hit** badges: a forced-small repeat (`why: forced tier (conf 1)`), tokens marked "stored answer - not re-bought", cost **$0** against an all-frontier cost of $0.000253.
- The shared **Logs** pane: `POST /route (force_tier=simple)` → **LOCAL CACHE HIT (no model call)**, then `GET /report` → measured savings.

### SRE Bot - `WebUI_sre_bot.png`

![The SRE Bot tab: an action approved, executed and undone](WebUI_sre_bot.png)

- The tab switch with **🚨 SRE Bot** selected; the alert form (auth-service · high · p95 latency), the webhook secret, the approver token and the on-call email.
- **Output · SRE Bot**: the auth-service action, status **undone** - id, fingerprint, the LLM's diagnosis with its confidence, `diagnosed by` LLM (frontier model), the proposal "Scale out auth-service by one replica", blast radius `low`, the reversal, the result ("Executed: … | Undone: …"), and `decided by` / `undone by` the on-call email.
- The shared **Logs** pane: the whole life of the action - **202 Accepted** → `pending` → `POST /approve` (bearer auth) → `executed` → `POST /undo` (bearer auth) → `undone`.

**How to reproduce them**
1. Boot `uvicorn app.main:app --reload --reload-dir app` and open `http://localhost:8000`.
2. On **⚖️ Cost Router**: click **↺ Fill Demo**, then **🚦 Route (auto-classify)**, and route the same task again for a local cache hit; try the other presets and the **Force** buttons; then click **📊 Weekly Cost Report**.
3. On **🚨 SRE Bot**: click **📟 Fire Webhook Alert** and wait for the card to reach `pending`; click **✅ Approve & Execute**, then **↩ Undo** on the executed card.

The route cards need a real `OPENAI_API_KEY`. The SRE card uses the LLM diagnoser, and falls back to the rule engine when the model cannot be reached (or the key is invalid).

---

## 6. Common failure modes

Three deliberate failures, each reproduced in `week16_notebook.ipynb` §9 - no file is edited to trigger them. The notebook passes overrides straight into `run_gate(**overrides)` and monkeypatches `sre.fingerprint`, so the app's source stays exactly as shipped:

### a) Mis-routing - drop a threshold, complex work goes to the SLM
§9 Failure 1 runs `run_gate(ROUTE_UP_THRESHOLD=0)`, which starts `eval_run.py` in a child process with that env var set, so the safety valve never fires. The two borderline cases route down to the SLM, the eval gate scores the resolved route (classifier + valve), accuracy falls to 8/10 - below the 0.9 floor - and `eval_run.py` exits non-zero. **Guard:** the routing-quality gate.

### b) Silent model upgrade - a tier re-pointed at a pricier model
§9 Failure 2 runs `run_gate(SMALL_MODEL='gpt-5.4-2026-03-05')`, re-pointing the small tier at the frontier id for that child process only. Routing accuracy is unchanged, but savings collapse (**57.5% → 13.5%** on the frozen set - only the mid tier still saves, because costs are billed by the model that actually served the call) and a server booted with that override would show the wrong pin on `/health`. Re-pointing at a model that is not on the price list at all collapses the savings the same way - it is billed at the highest listed price - and it is logged: at app startup, and on every call it serves. **Guard:** the eval gate's savings floor - 13.5% is under `routing_savings_floor` (40%), so `eval_run.py` exits non-zero even though every task routed right - plus model-id-keyed pricing, dated pins and the health chip surfacing all three models.

### c) Double remediation - disable the fingerprint dedupe
§9 Failure 3 monkeypatches `sre.fingerprint` in-process to return a random value per call, then restores it in a `finally`. Fire the same alert twice → **two pending actions** for one incident - two remediations waiting to be approved. **Guard:** the fingerprint dedupe in `accept_alert` - backed by the **unique index on open fingerprints in SQLite**, so the guarantee does not depend on a Python check winning a race - and `test_sre_duplicate_alert_is_idempotent`.

---

## 7. Run the tests

```bat
pytest -q
REM 135 passed - no key, no network, no GPU
```

The suite covers:
- **The router:** the health contract (three pins, the flags, both caps); every tier's task routed to its pinned model, the medium default kept medium, a short unclear task routed up, a task with both kinds of cue hedged to medium; **whole-word cues in every inflected form** (a cue inside another word - "reasonable", "information", "formation", "designer" - does not fire; "analyzing", "debugging", "planned", "formatted", "tagged", "step-by-step", "yes/no", "capitalise" do); the route-up safety valve; tier→model mapping; `force_tier` (a 400 that names the valid values, validated before routing, so a provider failure is a 502, never a "bad tier", and a bug in our own code is a 500, never blamed on the model).
- **Pricing and the caches:** billing by model id; an unlisted model billed at the highest listed price, with the startup warning; provider-cached input at the cached-input price; every token count the API reports kept; a **local cache hit makes no model call and costs $0**; the report counting local and provider cache hits apart; measured savings; the eval gate failing a re-pin that routes every task right but drops savings below its 40% floor; **the weekly window** (a record older than 7 days is not in the report).
- **The caps:** the cost ceiling counting with the tokenizer (a dense hex dump refused, long plain English admitted) and rejecting an oversized task **before the model is called** - the model call is counted by a spy, with no ledger record; the iteration cap (a diagnoser that replies unusably is re-asked; one that never converges stops at 8 attempts, the action is `diagnosis_failed`, and approving it is a 409); the model timeout with no retries, and its 504; **one alert's diagnosis attempts held under the ceiling together** (the rule engine answers once the next attempt would cross it); every provider error - a timeout, a connection error, a rate limit - mapped to `ModelTimeout` or `ModelError`, the client closed each time, and the call made with a 30 s timeout and no retries.
- **The middleware:** the header equals the body's `cost_usd`, an unbilled request carries none, and ten concurrent requests each get their own cost.
- **Security:** unsigned webhook → 401, bad signature → 401, valid signature → 202, a *validly signed but malformed*, over-long or non-UTF-8 payload → 422 rather than a 500, `hmac.compare_digest` alone decides both compares, non-ASCII credentials → 401 not 500; `/approve` without a bearer → 401, with a bad bearer → 401, with a good one → executed; an approver off the on-call roster → 403, and `decided_by` / `undone_by` recorded; only a JSON boolean decides an action (`"yes"`, `"true"`, `1` → 422); a body over 1 MiB → 413 before it is read, and one with no length → 411; settings that refuse an empty price list, an unsendable approver token, an empty webhook secret and a missing `DB_PATH`.
- **The SRE lifecycle:** pending → approve/execute, reject runs nothing, a duplicate while open (its receipt reporting the current status), 404 on an unknown id, a job queued ahead diagnosed first; **durability** (the action survives a store reload and can still be approved; at startup a run cut off by a restart becomes `execution_failed`, and an alert still queued is diagnosed; a moved store closes its old connection); **the seam** (the background job flipping `accepted` → `pending` without asking the model when `use_llm_diagnosis` is off, a 409 if you approve before the diagnosis lands); **dedupe against open incidents** (a decided incident's alert opens a new action; a more severe repeat escalates the open one, and re-rates a proposal waiting for a retry; two different incidents never share a fingerprint; the audit trail lists actions in arrival order); **concurrency** (twenty simultaneous deliveries → one action; twenty simultaneous approvals → one execution; twenty simultaneous undos → one reversal, counted through the `undo_fn` seam; with `approval_required` off, the bot's own run and a human approve → one run); **reversibility** (every proposal names its reversal; undo runs it once; a one-way or unexecuted action is a 409; a reversal that fails leaves the action `executed`); **execution failure** (a run that raises → `execution_failed`, still open, retried or rejected by a human); **diagnosis spend** (every attempt billed, on its own report line); whole-word alert categories matched on the description only, each firing on the incident it names (request volume is load, a thread pool is not the database pool, a busy database is load) and a named cause winning over its symptom (a full disk that makes writes error is the disk); every diagnosis saying which engine answered.
- **Odd input and failure paths:** a signed non-UTF-8 body → 422; a blank task, service or description → 422 (the model never called); a lone surrogate in `/route`, `/approve` or `/undo` → 422 that does not echo the input; a task containing special-token text (`<|endoftext|>`) counted as plain text, not a crash; a provider failure answered with a generic 502 that never echoes the provider's text; a model reply whose root cause is not text (`null`, a number, a list, blank) billed and asked again; the live diagnoser falling back to the rule engine when the model is down; an escalation that lands mid-diagnosis kept; `finish_reason` passed through; the cost header at `0.000000` on a local hit and absent from the 202.
- **The replay set:** three recorded payloads → the right diagnosis, proposal and blast radius; the set replayed twice creates no second action; and after the whole replay **every** action is still `pending` with `result: null` - nothing executed without a human.

`set "COSTGUARD_LIVE_LLM=1" && pytest -q` sends the ceiling test's one under-the-ceiling call to the real model instead of the stub - one real, billed call, using the key in `.env` (the quotes matter: without them `set` keeps the space before `&&`; `set COSTGUARD_LIVE_LLM=` turns it off again). The suite runs on the shipped defaults whatever your `.env` or shell says - it reads only that key from `.env`, and only in this mode. Outside it, the model URL is a dead local address, so a model call no test meant to make fails on your machine instead of reaching the provider.

Then the routing-quality gate:
```bat
python eval_run.py
REM routing set : 10 cases
REM accuracy    : 10/10 = 1.0  (floor 0.9)
REM by tier     : {'small': 5, 'medium': 2, 'large': 3}
REM cost        : $0.004559 actual vs $0.010722 all-frontier
REM saved       : $0.006163 (57.5%)  (floor 40%) - measured on this workload
REM VERDICT     : PASS          (exit code 0)
```

The gate fails below either floor - accuracy or savings - and the `VERDICT` line names which. **On this set there are no cache hits** - all ten tasks are distinct, so the **57.5% is routing alone**. Do not let anyone attribute part of it to the cache. (Local cache hits show up in `/report` once you actually repeat a request.)

---

## 7b. Deliberate simplifications - read this before you copy it into production

These are teaching shapes, not production components. Each is a seam, and each one names the thing that belongs in it.

### The queue is an in-memory Python list
`POST /webhook/alert` verifies the signature, returns **202 Accepted**, and hands the diagnosis to a FastAPI `BackgroundTasks` job. The "queue" behind that handoff is `app/queue.py` - **a plain Python list**. It is reachable only through `enqueue()` / `fetch()`, so a real broker (SQS, Redis Streams, RabbitMQ, Kafka) drops in behind those two functions **without the handler changing a line**. That is the entire reason the seam exists.

**What the list does not give you: redelivery.** A real broker holds an un-acked message and re-delivers it if the worker dies mid-job. This list cannot - **if the process dies mid-diagnosis, the queue loses the job, and nothing redelivers it.** The action row survives in the table, though, still `accepted`, and at the next startup `recover_interrupted()` re-queues it - recovery on restart, not redelivery. Redelivery while the process keeps running is a production practice we describe, not code we ship. Recovery also assumes one process owns the database: a second worker starting up would mark a run the first is still executing as `execution_failed`. There is also no worker process: the job runs in the same process, on a background thread.

What *is* durable is the state, and it is kept somewhere else on purpose: every state change goes to **SQLite**, so the paused action survives a restart even though an in-flight job does not. `queue.py` moves work and owns nothing; `store.py` owns state and moves nothing. The list is the transport; the table is the state.

### The sender signs; the server only verifies
The webhook requires a valid HMAC, so **the sender computes the signature** - the browser UI does it with Web Crypto keyed on the *Webhook secret* field, the notebook does it with Python `hmac`, and a real sender (a monitor such as PagerDuty, or any webhook provider) does it with a secret from its own store. The server side has exactly one job: **recompute the HMAC over the raw bytes and `compare_digest`** (`app/security.py`). There is no server-side signing endpoint - nothing that will sign an arbitrary payload for a caller - because that would be an oracle that hands out the very signatures the HMAC exists to gate. There is no replay window either: a production receiver also signs or checks a timestamp (Stripe's scheme) so a captured delivery cannot be re-sent later. In production the secret lives in the sender's secret store, never in page source; the dev value here is a stand-in you can see and change.

### The SRE diagnosis is LLM-backed live, deterministic in tests
Live root-cause diagnosis calls the frontier model (`app/llm.py:diagnose`). The tests and the replay set run the deterministic `rule_diagnose` instead (`handle_alert()` defaults to it, and the test suite sets `use_llm_diagnosis=false` for the webhook path), so they are reproducible with no key and no network, and the live path falls back to that same rule engine when the model cannot be reached (or the diagnoser itself fails, logged with its traceback). `diagnose_fn` is the seam that makes both paths one line apart, and because the diagnoser can be an LLM, the `IterationBudget` around it is not decorative: a reply that is not a usable diagnosis is asked again, and after `max_iterations` (8) attempts the action is `diagnosis_failed` - visible in `/actions`, and a 409 if anyone tries to approve it. **Note:** the *remediation proposal* stays a deterministic, scoped template (`app/sre.py:propose`) - the LLM diagnoses; it does not get to invent the action that runs. So the proposal can disagree with the diagnosis, and the approver sees both - which is the point of the gate.

### Remediation, undo and the on-call roster are simulated
`_simulated_run()` and `_simulated_undo()` return result strings instead of calling a platform API; `run_fn` and `undo_fn` are the seams where the real calls go. The simulated reversal runs inside the store's claim; a real one takes seconds, so it would run outside the transaction behind a state of its own, the way an approval claims `approved` before the remediation runs. The on-call roster is a list in config; in production `verify_on_call()` asks the schedule service.

### The classifier reads keywords, not meaning
`classify()` is a rule: whole-word cues plus length. That is what makes it free, instant and reproducible, and it is also its ceiling:
- **It only knows the words on its lists.** A hard question with no cue is a short "unclear" task: "Is it safe to drop the index on the orders table during peak traffic?" and "Should we shard the users table or add a read replica first?" both come back *simple at 0.55*, and only the route-up valve lifts them - to the mid model, not the frontier. "Summarize…" is not a cue either, so a summary goes the same way.
- **It cannot tell a cue's senses apart.** "plan" and "format" are verbs and nouns, so a task with both kinds of cue hedges to the middle tier (see `app/classifier.py` above).
- **It is English-only.** "Analysez la cause racine de cette panne" matches no cue and routes like any short unclear task.
- **Its confidences are fixed by rule, not measured.** 0.9, 0.85, 0.6 and 0.55 are labels the route-up valve compares against, not probabilities; the frozen eval set is what tells you whether the threshold is right.

In production the classifier is usually a model, picked by what the traffic needs:
- **An LLM** - a small, cheap model asked to return the tier as JSON (or with a forced choice). It handles phrasing, any language and the sense of a word, at the price of a call per request.
- **Classic ML** - logistic regression or gradient-boosted trees over TF-IDF or hand-made features (length, code ratio, question type), trained on your own traffic labelled with the tier that answered it well. Sub-millisecond on a CPU and easy to explain.
- **A small deep model** - a fine-tuned encoder (a DistilBERT-sized model) or an embedding model with a classifier head. Better at meaning than TF-IDF, still fast enough to run on every request.

Whichever you choose, two rules hold. **The router must stay much cheaper than the work it routes** - a classifier that costs as much as the call it saves has saved nothing. And **`classify()` keeps its signature**, so the model drops in behind it and the same eval set, the same route-up valve and the same measured report judge it. A model-based classifier also earns **its own local cache**: the same task text gets the same tier, so a repeat skips the classifier call the same way a repeat skips the answer - keyed on the exact task, with a TTL so a retrained classifier is not overruled by stale decisions.

### The cache is local and does not coalesce
The local cache is a process-level dict. Two concurrent misses for the same prompt both call the model - a production cache also coalesces concurrent misses for the same key ("single flight") and lives in a shared store such as Redis.

### The ledger and the cache live in memory, and grow
The cost ledger and the local cache are process-level and keep everything until the process stops - fine for a demo, unbounded in a long-running service. In production the ledger is OpenTelemetry span attributes aggregated in a collector, and the cache lives in Redis with a TTL.

---

## 8. Where this goes next

Every deliberate simplification is a seam you can extend:

- **Fold CostGuard onto your own service** - the router and the SRE bot wrap existing business logic; they don't replace it.
- **Harden the LLM diagnoser** (`app/llm.py:diagnose`) - a JSON schema for the reply; the rule engine remains the offline fallback.
- **Route the SRE bot's own diagnoses through the router.** The two systems share one service, one wrapper, one ledger and one ceiling, but every diagnosis goes to the frontier model (`settings.large_model` in `diagnose()`). Let the alert pick the tier instead - severity and category, so a low-severity queue lag can go to the mid model and a critical outage stays on the frontier - and route up a tier when a reply is unusable, inside the same iteration budget. Keep three things as they are: the remediation proposal stays a deterministic template, the human gate stays, and a diagnosis is never cached (two identical alerts can have different causes). Add a frozen set of alerts with known causes to the eval first, so a cheaper diagnosis tier has to earn its place - then `/report` can measure diagnosis savings against the all-frontier baseline, the same way it measures routing.
- **Swap the in-memory queue** for a real broker (SQS, Redis Streams, RabbitMQ, Kafka) behind `enqueue()`/`fetch()`, and the process-level cache for Redis behind the same interface.
- **Replace the keyword classifier** with a model - an LLM, a classic ML classifier or a small fine-tuned encoder - behind `classify()`, with its decisions cached, and let the eval set decide whether it routes better.
- **Swap SQLite** for Postgres - the partial unique index on open fingerprints is the same statement.
- **Make remediation real** behind `run_fn`, and the roster real behind `verify_on_call()`.
- **Add a replay window** to the webhook (a signed timestamp and a tolerance).

---

## Decisions

- **Three routing tiers, not two or five.** Every tier is complexity to maintain and test, and pays for itself only if it carries enough traffic. Three tiers map cleanly onto SIMPLE/MEDIUM/COMPLEX, and this build's frozen set carries medium work (rewrites, status updates) that neither the SLM nor the frontier is the right price for. Add a tier only when measured traffic is stranded between the ones you have, and give each tier its own eval-set coverage.
- **Route-up safety valve at 0.60 confidence.** The classifier's confidences are fixed by rule - 0.9 for a simple-task cue or for a reasoning cue on a long task, 0.85 for a reasoning cue or length alone, 0.6 for the medium default and for a task with both kinds of cue, 0.55 for short-and-unclear - so 0.60 is the line that routes exactly the short-and-unclear branch up one tier: a wrong cheap answer costs more (in rework and trust) than a right expensive one. Tune it only against the frozen set - the eval gate is what tells you whether a new threshold helped.
- **A process-level exact-match response cache, not Redis.** The lesson this week is the measurement discipline (local hits, provider-cached tokens, what each saved), which a process-level dict demonstrates without an external dependency; a real deployment would swap it for Redis behind the same interface. Redis would add setup cost to every environment for a lesson that isn't about distributed caching.
- **Fingerprint dedupe against open incidents, not a time-window debounce.** A duplicate is defined by its signature (the service and the description) while the incident is open, so a resend five minutes or five hours later is caught, and once the incident is decided the same alert is a new incident - a recurrence is never swallowed. A provider retry of a delivery whose incident is still open - the flapping-monitor and webhook-retry case - always gets the same action back; only an alert arriving after the incident is closed opens a new one, and that one waits at the gate like any other. A more severe repeat escalates the open action instead of being dropped. A time-window debounce would either miss slow duplicates or suppress genuinely distinct repeat incidents.
- **A 202 + a background task, not a real broker.** The point is the *seam* - verify, ack, hand off - and a list behind `enqueue()`/`fetch()` teaches that shape in twenty lines you can run with no infrastructure. Shipping SQS or Redis Streams would add a cloud account or a container to every environment for a lesson that is about the handoff, not the transport. The cost is stated plainly: **no redelivery.** See §7b.
- **SQLite for the paused action, not Postgres or Redis.** State that outlives a request has to be in a table, and SQLite is a table with no server, no container and no credentials. The partial unique index on open fingerprints is the same statement against Postgres.
- **LLM diagnosis live, deterministic rule engine in tests, for the SRE bot.** Root-cause analysis is reasoning, so the live path calls the frontier model. But the approval-gate demo and the idempotency tests must be reproducible with no key and no network, so they run `rule_diagnose`; the live path also falls back to it when the model cannot be reached or the diagnoser itself fails. The `diagnose_fn` seam is what keeps the two exactly one line apart. The remediation *proposal* stays a deterministic template - the model diagnoses, it does not choose what executes.
- **Inflect the classifier's cues from a dictionary, not a stemmer.** "Analyzing the outage" must route like "Analyze the outage", so every cue has to match its inflected forms. A stemmer reaches them by cutting words down, and cuts too far - "reasonable" to "reason", "formation" to "format" - firing a high-confidence cue on the wrong task. LemmInflect generates the real forms of each cue once, at import, and the match stays whole-word.
- **Count the ceiling's tokens with the tokenizer, not a characters-per-token guess.** A guess is right for English and 2-3x low for dense text, which is exactly what a runaway request carries. `tiktoken` counts what the provider bills; its vocabulary file ships with the package so the tests stay offline.
