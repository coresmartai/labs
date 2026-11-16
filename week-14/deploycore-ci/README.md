# DeployCore - Week 14

**Applied GenAI & Agentic AI Engineering Course - CI/CD for AI Applications: GitHub Actions with Model + Prompt Versioning**

An SRE answer service whose **shipping decision is made by a pipeline, not a human**.
Four jobs run on every pull request and every push to `main` - `test → eval-gate →
build → deploy` - and two of them, `eval-gate` and `deploy`, exist only because this
is an AI service. They answer the two risks a normal green build misses: **a
behavioural input changed** - so prompts are versioned files, the model id is pinned
by a test, and the deploy stamps both onto the image - and **answer quality dropped**
- so a golden-set eval gate blocks the deploy when the *answers* regress even though
every unit test is green.

## Patterns

| Pattern | Where it lives | Entry point |
|---|---|---|
| Prompts as versioned code (`PROMPT_VERSION` selects the file) | `app/prompts/answer-v4.txt`, `app/llm.py` `load_answer_template` | `POST /ask` |
| Model pinning enforced by a test | `tests/test_versioning.py` `test_model_pin_is_enforced` | `pytest -q` |
| Eval gate as a deploy gate (pass rate → exit code) | `app/eval.py` `run_eval`, `eval_gate.py` | `python eval_gate.py`, `GET /eval` |
| Provenance stamp on every build (prompt + model + SHA) | `Dockerfile` `ARG GIT_SHA`, `app/main.py` `/version` | `GET /version` |
| The dependency graph as the shipping policy | `.github/workflows/ci.yml` `needs:` | GitHub Actions |

## 1. Project layout

```
DeployCore/
├── .github/
│   └── workflows/
│       └── ci.yml            ← test → eval-gate → build → deploy
├── app/
│   ├── __init__.py
│   ├── config.py             ← typed Settings; pinned model, PROMPT_VERSION, threshold
│   ├── schemas.py            ← request/response + the eval scorecard shapes
│   ├── llm.py                ← versioned prompt loader + the answer call
│   ├── eval.py               ← golden-set loader, groundedness scoring, the scorecard
│   ├── main.py               ← FastAPI routes
│   └── prompts/
│       ├── system.txt        ← shared operator persona
│       ├── answer-v4.txt     ← ACTIVE prompt (PROMPT_VERSION=answer-v4)
│       └── answer-v3.txt     ← previous version, kept for rollback + the gate demo
├── data/
│   └── golden_set.jsonl      ← 5 cases the gate scores on every push
├── tests/
│   ├── __init__.py
│   ├── conftest.py           ← env-stub fixture; supplies OPENAI_API_KEY from the env
│   ├── test_endpoint.py      ← route smoke + contract tests
│   ├── test_versioning.py    ← the model-pin and prompt-version guards
│   ├── test_eval_gate.py     ← the gate runs end to end; why answer-v3 regresses
│   └── test_no_committed_secrets.py
├── pytest.ini                ← testpaths = tests; the `live` marker
├── tests_live/
│   └── test_live_model.py    ← really calls the model; not collected by default
├── eval_gate.py              ← CLI wrapper: scorecard → exit code (what CI runs)
├── Dockerfile                ← multi-stage, non-root, stamped with GIT_SHA
├── docker-compose.yml        ← optional: run the built image locally
├── index.html                ← browser UI: ask + run the gate
├── week14_notebook.ipynb     ← curl + requests walkthrough of every route
├── WebUI.png                 ← UI state: an answer with its provenance stamp
├── WebUI_eval.png            ← UI state: the eval-gate scorecard, 5/5 passed
├── GitHub_new_PR.png         ← a PR held by the two required checks
├── requirements.txt
├── .env.example
├── .dockerignore
├── .gitignore
└── README.md
```

There is **no `.env` in the repo** - it is git-ignored and you create it in §3.

This build has no `jobs.py`, no `tasks.py` and no queue on purpose: nothing here runs
long enough to need one. A queue enters the picture in a separate build, where the
ingestion pipeline first has work that cannot fit inside an HTTP request.

## 2. What this app does

- Answers an operational question about `billing-api` from a runbook context, and
  stamps every answer with the **model id** and the **prompt version** that produced it.
- Loads the active prompt from `app/prompts/<PROMPT_VERSION>.txt`, so a prompt change
  is a git diff, a review, and a CI run - not an untracked edit in someone's console.
- Scores a 5-case golden set and reports a pass rate against `EVAL_THRESHOLD`, over
  HTTP (`GET /eval`) and as a CLI exit code (`python eval_gate.py`).
- Serves the provenance triple - `prompt_version`, `model`, `git_sha` - at `GET /version`,
  which the deploy job asserts against the running container before it ships it.
- **Does NOT** queue background work, expose metrics, or trace requests. There is no
  broker and no OpenTelemetry here - this build is only about the shipping decision.

## 3. Setup (5 min)

```bash
python -m venv .venv && .venv\Scripts\activate     # Windows
pip install -r requirements.txt
copy .env.example .env                              # then put a real OPENAI_API_KEY in .env
uvicorn app.main:app --reload
```

Open `http://localhost:8000`. The health chip should read
`Online · gpt-5.4-mini-2026-03-17`.

**A real key is required to run the app.** The answer path always calls the pinned
model through the OpenAI SDK - there is no scripted fallback - so the app and the
eval gate need `OPENAI_API_KEY` and spend real (small) money. The test suite does
not: it stubs the OpenAI client, so `pytest -q` is free and offline. That is deliberate: the gate
scores the *exact* answer path you ship, and a weakened prompt genuinely weakens a
real answer. The cost is the price of measuring real quality; keep the golden set
small and pin `temperature=0` to keep the gate cheap and as repeatable as a live
model allows.

Docker is optional. If you want the artefact the pipeline builds:

```bash
docker compose up --build
```

## 4. Try it out

Health, and the provenance triple:

```bash
curl -s http://localhost:8000/health
curl -s http://localhost:8000/version
```

Ask a question (the answer carries the prompt version that produced it):

```bash
curl -s -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d "{\"question\": \"billing-api is failing its readiness check\"}"
```

Run the gate exactly as CI runs it:

```bash
python eval_gate.py
```

```
  [PASS] disk-full            grounded=0.95 markers_ok=True
  ...
eval pass rate: 1.00 (5/5)  threshold: 0.80  model=gpt-5.4-mini-2026-03-17  prompt=answer-v4
EVAL GATE PASSED.
```

### Notebook
`week14_notebook.ipynb` walks every route with `requests`, and runs the gate both
ways - passing, then regressed.

### Browser UI
`index.html` is a single-file browser UI. Ask a question, click the `⌑ version` chip
for the provenance triple, and hit **Run eval gate** to watch the same scorecard CI
reads. The two states the video shows are captured below.

![DeployCore - an answer with its provenance stamp](WebUI.png)

![DeployCore - the eval-gate scorecard](WebUI_eval.png)

### The same policy, enforced on a pull request
Mark `test` and `eval-gate` as required checks on `main` and the merge button is
disabled until both are green - the `needs:` graph and branch protection are the
same rule, one for the pipeline and one for the human.

![A pull request held open by the two required checks](GitHub_new_PR.png)

## 5. Failure modes - the toggles

### a) A regressed prompt - the eval gate earns its place
Set `PROMPT_VERSION=answer-v3` in `.env` (the pre-citation prompt) and run
`python eval_gate.py`. The pass rate falls to 0.00, the script exits `1`, and in CI
the `build` and `deploy` jobs never become eligible. **Nothing in `app/` changed and
every unit test still passes** - which is the entire argument for the gate.
**Revert:** `PROMPT_VERSION=answer-v4`.

### b) An unpinned model sneaks back in
Change `openai_model` in `app/config.py` to `gpt-5.4-mini` (or any `-latest` alias)
and run `pytest -k model_pin`. Red immediately, in the `test` job, before the gate
even runs. **Revert:** restore the dated id.

### c) A deploy that does not know what it is
Break the `/version` route (drop `prompt_version` from the response) and run
`pytest -k version_route`. The contract test fails - and in CI the deploy job's
"verify the image serves the provenance triple" step fails against the real running
container. **Revert:** restore the field.

## 6. Run the tests

```bash
pytest -q
```

**22 passed**, in under a second - no GPU, no network, no Docker. Needs `.env` from §3: settings validate at import, so collection fails without `OPENAI_API_KEY` (the model itself is stubbed).
The model is stubbed in `tests/conftest.py`, so every run gives the same result.
The checks that really call the model live in `tests_live/` and are not collected
by default - run them deliberately with `pytest tests_live -q` and a real key.

| Test file | Pins |
|---|---|
| `test_endpoint.py` | `/health`, `/ask` provenance stamp, empty question → 422, `/eval` scorecard, groundedness scored from the answer text |
| `test_versioning.py` | no unpinned model id in config/env/compose/CI; prompts are versioned files; a bad `PROMPT_VERSION` fails loudly; `/version` triple; `GIT_SHA` build arg; the `needs:` graph in `ci.yml` |
| `test_eval_gate.py` | the gate runs end to end, `answer-v3` drops the citation instruction that makes it pass, threshold comes from config |
| `test_no_committed_secrets.py` | `.env` is never *tracked* by git, and no live-format key appears in any text file we ship - your own local `.env` and all binaries are skipped by design (see the module docstring) |

## 7. Where this goes next

- **A background queue and a cost-and-quality trace:** the same service with `/ingest`
  returning `202` and a job id in milliseconds while a worker processes the corpus
  (retries, idempotency, a dead-letter queue), and `/ask` answering a question wrapped
  in a real OpenTelemetry trace carrying `cost_usd` and `groundedness`.
- **An observability architecture** that reads the provenance stamp this pipeline
  writes - when groundedness drops, `/version` is what tells you which build did it.
- **Reliability engineering** - debugging the answers this pipeline now gates, with
  prompt versioning as the debugging tool.

## 8. Design decisions

- **The eval gate scores the shipped path, not a copy of it.** `app/eval.py` calls the
  same `answer_question()` the `/ask` route calls. A gate that scores a different code
  path from the one you deploy is decoration.
- **Rule-based scoring, not an LLM judge - here.** An adversarial harness would use a
  judge model; this gate uses a cheap, deterministic textual groundedness score over
  the model's answer. Generating the answers costs a few cents, but the *scoring* is
  free and repeatable - a judge model would pile more cost and non-determinism on top.
  Keep the golden set small so the gate stays fast on every push. Richer judges belong
  in a nightly job.
- **Prompt files carry their version in the filename.** `answer-v4.txt`, not
  `answer.txt`. It makes "which prompt produced this answer?" answerable after the
  fact, and it makes rollback a config change rather than a git archaeology session.
- **`ubuntu-latest` is allowed; `gpt-5.4-mini-latest` is not.** The pin guard matches
  model ids specifically. A guard that shouts about unrelated things is a guard the
  team switches off.
- **No queue, no tracing, no metrics here.** Every file in this build exists because
  the CI/CD story needs it. Infrastructure this build does not use is infrastructure
  the reader has to skim past.
