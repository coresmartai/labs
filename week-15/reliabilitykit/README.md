# ReliabilityKit — Week 15

**Applied GenAI & Agentic AI Engineering Course.** The unglamorous production-reliability layer that takes up a large share of real AI-engineering time and almost no course teaches: a hallucination debugger, a Pydantic enforcement middleware with a parsing-fallback handler, a frozen-test-set model-upgrade gate, and a prompt-version CI workflow — all applied to one working app.

## Patterns at a glance

| Pattern | Endpoint / entry-point | File |
|---|---|---|
| Four-root-cause hallucination decision tree (deterministic, no LLM) | `POST /diagnose` | `app/debugger.py` |
| Pydantic enforcement middleware + parsing-fallback handler (retry → correction → circuit breaker) | `POST /generate` | `app/enforcement.py` |
| Model-upgrade A/B on a frozen test set | `POST /upgrade-check`, `eval_run.py` | `app/upgrade.py` |
| Prompt-version CI workflow: versioned registry + CI SHA-stability check | `GET /prompts`, `.github/workflows/reliability-ci.yml` | `app/prompts.py`, `test_prompt_shas_are_stable` |

## 1. Project layout

```
root/
├── app/
│   ├── __init__.py
│   ├── config.py        ← Settings: TWO model ids + rollback_trigger + ladder/gate thresholds
│   ├── schemas.py       ← RootCause enum, ExtractedFields contract, all wire models
│   ├── llm.py           ← thin OpenAI wrapper; takes a model arg (so the A/B can score two ids)
│   ├── debugger.py      ← the hallucination decision tree as deterministic code
│   ├── enforcement.py   ← Pydantic enforcement middleware + parsing-fallback ladder + circuit breaker
│   ├── upgrade.py       ← frozen-test-set loader + A/B + verdict
│   ├── prompts.py       ← versioned prompt registry (tag + SHA)
│   └── main.py          ← FastAPI routes (/, /health, /readme + the 4 above)
├── tests/
│   ├── __init__.py
│   ├── conftest.py      ← stub key at import; keeps your .env out; resets settings + breaker per test
│   ├── test_endpoint.py ← 45 smoke + contract checks (32 tests - one runs over 11 shapes, one over 4 settings; no key, no network)
│   ├── test_no_committed_secrets.py  ← `.env` never committed; no live key in the shipped tree
│   └── stub_model.py    ← deterministic stand-in models, used by the tests only
├── data/
│   └── frozen_test_set.json   ← 10 golden severity cases - the set that CANNOT change
├── eval_run.py          ← CI upgrade gate: live A/B of both models on the frozen set; exits non-zero on rollback-risk
├── UPGRADE_DECISION_LOG.md  ← the repeatable procedure + the fill-in template
├── .github/workflows/reliability-ci.yml  ← pytest on every PR + the upgrade gate (on demand, and on pull requests that change the models, the gate or the frozen set; it can also run on merge if you set that up)
├── index.html           ← browser UI driving all four toolkit endpoints
├── week15_notebook.ipynb ← !curl + httpx walkthrough of every endpoint
├── WebUI_*.png          ← UI screenshots: diagnose, generate, upgrade A/B, prompt registry
├── requirements.txt
├── pytest.ini
├── .env.example
├── .gitignore
├── .gitattributes
└── README.md
```

Four modules carry this toolkit — `debugger`, `enforcement`, `upgrade`, `prompts` — on top of the standard `config / schemas / llm / main` baseline. There is no `tools.py`: ReliabilityKit is not a tool-calling app; its job is to make an *existing* system trustworthy. It **runs on its own** — clone it, `pip install -r requirements.txt`, `pytest -q`.

**The prompt-version CI workflow** is the pairing of `app/prompts.py` (each prompt version carries a content SHA) with `test_prompt_shas_are_stable`, which `.github/workflows/reliability-ci.yml` runs on every PR: edit a prompt and its SHA changes, the test goes red, and - once `test` is a required check in your branch protection - the change cannot merge until it is a deliberate, reviewed bump. A prompt change is a deployment, so CI treats it like one.

## 2. What this app does

- **Diagnoses a "hallucination" into one of four root causes** - retrieval gap, prompt ambiguity, model mismatch, parsing failure - each with a different layer-appropriate fix.
- **Enforces a Pydantic output contract** and, when parsing breaks, climbs a fallback ladder instead of shipping prose.
- **Gates model upgrades** by A/B-testing a candidate model against the production pin on a frozen test set, returning `promote` / `hold` / `rollback-risk`.
- **Versions every prompt** with a content SHA so a prompt change is a reviewable, regression-tested deployment.
- **Does NOT** retrain or fine-tune anything, and does NOT auto-promote a model - the gate produces a verdict; a human pulls the trigger.

## 3. Setup (5 min)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env   then set OPENAI_API_KEY
uvicorn app.main:app --reload
```

Open `http://localhost:8000` for the UI, `http://localhost:8000/readme` for this file, `http://localhost:8000/docs` for Swagger.

**A real `OPENAI_API_KEY` is required — the app always runs live.** `/generate` and
`/upgrade-check` call the model on every request, so the process exits loud at startup if the
key is missing. `/diagnose` and `/prompts` make no model call, but they run in that same server,
so it still needs the key to boot. The CI gate `python eval_run.py` scores both models live and
exits 3 without a key. **Only `pytest -q` runs with no key** - the tests use a stand-in model.

**`.env` is never committed — create your own from `.env.example`.**
`tests/test_no_committed_secrets.py` fails the build if a committed one appears. Ship
`.env.example` only.

## 4. Try it out

```bash
# Root-cause diagnosis (no model call - nothing billed)
curl -s -X POST http://localhost:8000/diagnose -H "Content-Type: application/json" -d "{\"output_parsed\": false, \"retrieval_hits\": 3, \"top_score\": 0.7, \"claim_supported_by_context\": true, \"instruction_is_specific\": true, \"stronger_model_succeeds\": false}"

# Enforced generation, forcing the fallback ladder
curl -s -X POST http://localhost:8000/generate -H "Content-Type: application/json" -d "{\"text\": \"All auth is down across every region.\", \"force_fallback\": true}"

# Model-upgrade A/B on the frozen set
curl -s -X POST http://localhost:8000/upgrade-check -H "Content-Type: application/json" -d "{}"

# Prompt registry
curl -s http://localhost:8000/prompts
```

The **notebook** (`week15_notebook.ipynb`) walks every endpoint twice - an executable `!curl` cell and
the same call in Python - then reproduces the failure modes in-process, including a real **503**
from the open breaker driven through `TestClient`. The **browser UI** (`index.html`) drives all four
toolkit actions, and the upgrade view lays **both models' answers side by side, case by case**,
flagging any row that regressed. `WebUI_diagnose.png`, `WebUI_generate.png`, `WebUI_upgrade.png`
and `WebUI_prompts.png` show the four toolkit actions in the browser UI.

## 5. Common failure modes

### a) Output never parses (parsing failure)
The model returns prose instead of JSON. `app/enforcement.py` salvages a `{...}` block, then runs up to `FALLBACK_MAX_ATTEMPTS` correction prompts. If all rungs fail it returns `ok=false, rung="exhausted"` - never a half-parsed object.

### b) Circuit open (503)
After `CIRCUIT_BREAKER_THRESHOLD` consecutive failures - a ladder that runs out of rungs, or a model call that fails - the breaker trips. The request that trips it still gets its own `ok=false, rung="exhausted"` result; every request after that gets a 503 without calling the model. This protects the provider bill and the incident: a run of failures means something upstream is broken, and hammering it makes it worse. It closes on its own: after `CIRCUIT_COOLDOWN_SECONDS` (30 s) requests are tried again - the next success closes it, the next failure re-opens it for another cooldown.

### c) Candidate model regresses (rollback-risk)
`/upgrade-check` (and `eval_run.py`) score both models on the frozen set. If the candidate drops more than `UPGRADE_REGRESSION_TOLERANCE` below baseline, the verdict is `rollback-risk` and the gate exits non-zero - the upgrade is blocked.

### d) Unknown prompt version
`app/prompts.py:resolve_tag` refuses a tag with no template (`UnknownPromptVersion`) - it is never quietly swapped for another version, because serving a different prompt and stamping *its* SHA on the result is still the wrong prompt. A misconfigured `PROMPT_VERSION` stops the server at startup (and `python eval_run.py` with exit 3), exactly like a missing key.

### e) No candidate model
Leave `CANDIDATE_MODEL` empty and the app still starts - `/diagnose`, `/generate` and `/prompts` work as usual. Only the gate refuses: `/upgrade-check` answers **400** ("no candidate model: set CANDIDATE_MODEL, or pass candidate_model in the request") and `python eval_run.py` exits **3**, both before any model call. An empty model id is never filled in with the production pin, which would score production against itself and call it a comparison.

## 6. Run the tests

```bash
pytest -q          # 48 passed, no key, no network, no GPU
```

| Test group | Pins |
|---|---|
| `test_health`, `test_prompts_registry_marks_one_active` | UI contract: health surfaces both model ids + the active prompt version and its SHA; registry rows are `{tag, sha, active}`, exactly one active |
| `test_diagnose_*` (5) | The four decision-tree leaves each return the right root cause + layer, in priority order; the endpoint returns the schema |
| `test_enforce_*` (3), `test_circuit_breaker_trips_after_threshold` | Strict parse, JSON salvage, the correction-prompt rung (it hands the model the real validation error), the breaker tripping |
| `test_upgrade_gate_*` (3) | Promote on tie/better, **hold inside tolerance** (and `eval_run.py` exits 0 on it), rollback-risk on regression |
| `test_hold_is_unreachable_on_the_ten_case_frozen_set` | proves the honesty note below is *arithmetic*, not an excuse |
| `test_scoring_forgives_format_not_content` | a formatted answer (`High.`, `**severity: high**`) scores as the label it is; a hedge (`high, maybe critical`) is kept as written and scores wrong |
| `test_frozen_set_hash_pins_the_shipped_ruler`, `test_prompt_shas_are_stable` | the ruler and the prompts are pinned: `cc4ef1b5a994` over the real 10-case set; `763a071b330a` / `82c5816cce39` / `730d86aa1f29`; a malformed frozen set is refused on load, and `/upgrade-check` answers 500 for a broken or missing set, never 502 |
| `test_correction_rung_failure_is_502_not_500` | a provider error on the correction rung is a 502, not an unhandled 500 |
| `test_correction_rung_failure_counts_toward_the_breaker` | that failure still counts toward the breaker |
| `test_correction_prompt_carries_the_incident_text` | the correction rung is shown the incident, not just its own bad output - or it "fixes" that into a valid answer about nothing |
| `test_generation_call_outage_trips_the_breaker` | an outage on the FIRST model call - the likeliest one - counts too, and the open circuit then spares the provider |
| `test_generate_breaker_http_contract` | what the caller sees: exhausted results (the tripping one included), then a 503 with no model call; every result stamps the prompt it rendered + that prompt's SHA |
| `test_empty_completion_is_a_failure_not_an_answer` | an empty answer fails the call - it is never scored as a wrong label |
| `test_salvage_handles_the_shapes_a_model_actually_returns` (11) | balanced-brace salvage: chatty, fenced, nested, trailing object, truncated - and a stray `{` or a non-answer object before the JSON |
| `test_every_prompt_version_renders_the_incident_text` | every rollback target still renders `{text}` - a rollback must WORK |
| `test_unknown_prompt_version_is_refused_not_swapped` | an unknown tag is refused everywhere, and a bad `PROMPT_VERSION` fails at startup |
| `test_generate_rejects_blank_text` | an empty or whitespace-only incident is a 422, before any model call |
| `test_settings_refuse_values_that_break_the_app` (4) | a breaker threshold of 0, a negative retry count or tolerance, a zero timeout: each stops the app at startup |
| `test_the_scanner_has_teeth` | the secret patterns match a real credential and skip the placeholder |
| `test_upgrade_report_carries_rollback_trigger` | every report names the metric that halts the canary |
| `test_eval_run_reports_the_real_model_ids` | the gate's output names the real model ids - a report that says "baseline" is not evidence |
| `test_no_candidate_refuses_the_gate_but_the_app_still_runs` | no `CANDIDATE_MODEL`: the app still serves, the gate refuses (400 / exit 3) before any model call, and an empty model id is never defaulted to production |
| `test_env_is_never_tracked_by_git` | your own `.env` is fine and expected; a committed one is not |
| `test_no_live_keys_in_shipped_files` | no live-format key anywhere in the shipped tree |

### The `hold` band, and why it needs a hundred cases

`hold` fires when the candidate lands **just below** baseline but inside the tolerance
(`-0.02 <= delta < 0`) — the band exists so you do not chase noise. It is covered by
`test_upgrade_gate_holds_within_tolerance`, which builds its **own synthetic 100-case set**.

It has to. With the **ten** cases in `data/frozen_test_set.json`, the smallest non-zero delta is
`1/10 = 0.1` — **five times** the 0.02 tolerance — so `hold` is *arithmetically unreachable* on
the shipped set. That is not a bug in the band, it is what a ten-case ruler can and cannot
measure, and it is why production frozen sets run into the hundreds. The test does **not** touch
`data/frozen_test_set.json`: the frozen set is frozen, and its hash `cc4ef1b5a994` stays true.

### The band is one-sided, on purpose

`delta >= 0` promotes — the bar is *at least as good*, not *strictly better*, because a
candidate that ties on quality and wins on cost or latency is still worth promoting. So `hold`
only ever applies **below** baseline. Do not "fix" this into a symmetric band.

## 7. Where this goes next

- **`UPGRADE_DECISION_LOG.md`** is the repeatable procedure: write the rollback trigger down
  *first*, freeze the ruler, run both ids, read the delta against the band, sign the verdict.
  Copy the template for every upgrade — including the ones where you decide to do nothing.
- **CostGuard** routes per request between a small and a large model; this frozen-set gate is exactly how you prove the cheaper model is safe to route to.

## 8. Decisions

- **Decision tree is deterministic code, not an LLM call.** A diagnosis must be reproducible and explainable, so the same signals always yield the same verdict; an LLM judge would add cost, latency, and non-determinism to the one thing that needs to be a fixed reference.
- **Circuit breaker is process-level, not per-request.** Consecutive parse failures almost always mean a broken prompt or model, so the breaker shares state across requests (under a lock - the sync routes run in a threadpool) to fail fast for everyone; a per-request reset would let a broken deploy keep burning tokens on every call. It recovers by itself after a cooldown (half-open), so a brief provider blip costs about 30 seconds of 503s, not an outage that lasts until someone restarts the process.
- **Frozen test set ships in the repo with a stamped hash.** Reproducible A/B requires the set to be immutable and verifiable, so we hash it into every report; storing it in an external mutable store would make two runs incomparable the moment someone edits a row. The hash pins the *cases*; `scoring_prompt_sha` on the same report pins the question the models were asked (`app/upgrade.py:SCORING_PROMPT`). The answer normalisation (`app/upgrade.py`) and the call settings (`app/llm.py`) are code, so two reports are comparable only if both hashes match and that code is unchanged - see step 2 of `UPGRADE_DECISION_LOG.md`.
- **Production is pinned to a dated snapshot, never `-latest`.** The whole point is that silent upgrades break evals, so the production pin is an immutable dated string (`gpt-5.4-mini-2026-03-17`) and an upgrade is an explicit, gated event rather than a string swap.

### The candidate has no date in its id — read the docs, not the string

`candidate_model` is **`gpt-5.6-luna`**, a plain id with no date in it. That looks like a
violation of the rule above, so it is worth being explicit about why it isn't:

**The vendor ships `gpt-5.6-luna` under this one plain id; there is no dated variant to pick.**
Newer model families increasingly work this way. Some vendors document that a plain id is a
fixed snapshot and ship any update under a new id; others are less explicit.

So the date is no longer the test. The rule "never run on a moving pointer" still holds - what
changes is how you check it: the id string cannot tell you whether the model behind it is fixed;
only the vendor's documentation can. The report records what it can - `served_models`, the id
the provider says it actually ran, next to the id requested - and for `gpt-5.6-luna` that is the
plain id itself. So:

- **Read the docs before you trust a score.** If the vendor documents the id as fixed, an A/B
  against it is as solid as one against a dated pin.
- **Promote exactly the id you scored.** A `promote` verdict clears that id on that frozen set -
  not a nearby string, not a newer release.
- **If it is not documented as fixed, treat the score as provisional.** Re-run the gate before
  every rollout, and weigh that uncertainty in the promote/hold decision alongside the eval
  delta.

This is the honest version of the pinning discipline: the rule survives contact with a real
vendor catalogue that keeps changing how it names models.
