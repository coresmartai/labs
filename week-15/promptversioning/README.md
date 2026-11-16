# Prompt Versioning + Regression CI

**Applied GenAI & Agentic AI Engineering Course.** A prompt change is a deployment. This package treats prompts like code: versioned files in Git, a frozen golden set, and a regression gate that blocks a PR when a prompt change drops the score.

## Patterns at a glance

| Pattern | Endpoint / entry-point | File |
|---|---|---|
| Versioned prompts as Git-diffable files (tag + content SHA) | `GET /prompts` | `app/registry.py`, `prompts/*.txt` |
| Classify with the active (or an A/B) prompt version | `POST /classify` | `app/llm.py`, `app/main.py` |
| Regression gate on a frozen golden set, scored on the **raw** answer | `POST /regression-check`, `regression_run.py` | `app/regression.py` |
| CI that fails the PR on a prompt regression (and blocks the merge once the check is required) | `.github/workflows/prompt-regression.yml` | `regression_run.py` (exit code = gate) |

## 1. Project layout

```
root/               ← clone this folder as your repo root
├── app/
│   ├── __init__.py
│   ├── config.py        ← Settings: model pin + active_prompt_version + regression_threshold
│   ├── schemas.py       ← Intent literal, Classify + Regression request/report contracts
│   ├── registry.py      ← file-backed prompt registry (tag + content SHA)
│   ├── regression.py    ← golden-set scorer + gate verdict
│   ├── llm.py           ← thin OpenAI wrapper: complete() = the raw answer, classify() = one intent
│   └── main.py          ← FastAPI routes (/, /health, /readme, /prompts, /classify, /regression-check)
├── prompts/
│   ├── classify@v1.txt  ← vague: never names the labels (the model invents its own)
│   ├── classify@v2.txt  ← names four labels - two of them in the wrong words
│   └── classify@v3.txt  ← strict, closed-set, one word (the active version)
├── data/
│   └── golden_set.json  ← 12 frozen labelled cases - the set the gate scores against
├── .github/
│   ├── workflows/prompt-regression.yml  ← GitHub Actions: pytest on every PR + the prompt gate
│   └── PULL_REQUEST_TEMPLATE.md         ← the checklist a prompt PR must satisfy
├── tests/ (conftest.py, test_endpoint.py, test_no_committed_secrets.py, stub_model.py, __init__.py)
├── regression_run.py    ← the CI gate: scores with the real model, exits non-zero below threshold
├── index.html · week15_notebook.ipynb
├── WebUI_*.png          ← UI screenshots: classify, gate PASS, gate FAIL, Compare All Versions
├── requirements.txt · pytest.ini · .env.example · .gitignore · .gitattributes · README.md
```

> **The CI assumes repo root == this folder.** Every step runs from the repository root, so
> `requirements.txt`, `regression_run.py` and the `prompts/*.txt` / `data/golden_set.json`
> change-detection paths all resolve there. So **clone this folder as your repo** (that is also
> why `.github/` lives here). To nest it inside a bigger repo, two changes are needed: move
> `.github/` to the repo root — GitHub only reads workflows from `<repo-root>/.github/workflows/`,
> and ignores one anywhere else — and add `defaults: run: working-directory: <path/to/this/folder>`
> to the workflow, so every step (and the change detection) runs from here. Miss either one
> and the gate silently never runs — which is worse than a gate that fails.

The two modules that carry this lesson are `registry.py` (prompts on disk so Git diffs them) and `regression.py` (the gate). There is no `tools.py` — this package is about the discipline around prompts, not tool calls.

This package is **self-contained**: clone it, `pip install -r requirements.txt`, `pytest -q`.

## 2. What this app does

- **Versions every prompt** as a file with a content SHA, so a prompt change is a reviewable diff and a tagged release.
  The SHA pins the prompt *template* - the file's text. The one-line system message and the call settings
  (`max_completion_tokens`, temperature) live in `app/llm.py`: they are code, so a change there goes
  through ordinary code review, and it does not change any `prompt_sha`.
- **Classifies** a support message into one of four intents using the active prompt version (or an A/B override).
- **Runs a regression gate** that scores a prompt version against a frozen golden set and returns `gate_passed`. It scores the model's **raw** answer, so a prompt that stops honouring the output contract cannot slip through (see §5).
- **Ships a CI workflow** that runs `pytest` on every PR and the gate on any prompt-file or golden-set change; a failing check blocks the merge once you make it required (§3).
- **Refuses any prompt version that does not exist** — `/classify` and `/regression-check` answer 404 and the CLI exits 2; it is never silently swapped for the active version. A version must be shaped `name@vN`, so a path such as `../requirements` is refused before it touches disk. No version at all means the active one.
- **Does NOT** auto-bump the active version — promotion is a deliberate config change (`ACTIVE_PROMPT_VERSION`, then a restart) after the gate goes green.

## 3. Setup (5 min)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env
# set OPENAI_API_KEY - REQUIRED. The app always runs live: /classify and /regression-check
# call the model, so the server refuses to boot without a key. The CI gate
# `python regression_run.py` scores with the real model too. Only `pytest -q` needs no key.
# `.env` is never committed - create your own from `.env.example` -
# `tests/test_no_committed_secrets.py` fails the build if a committed one appears.
uvicorn app.main:app --reload
```

The CI gate scores with the **real pinned model** - the same `llm.complete` call `/regression-check`
makes - so what CI measures is what production will answer. In GitHub, add the key once as a
repository secret named `OPENAI_API_KEY` (Settings → Secrets and variables → Actions); the workflow
passes it to the gate. Without it the gate exits **3** and the build is red - it never falls back to
anything that could read as a pass.

**A red check only blocks a merge once it is required.** Do it once: Settings → Rules → Rulesets
(or Branches → branch protection) → require the status checks **`test`** and **`regression`**. The
workflow runs on every pull request, so both checks always report; the `regression` job decides for
itself whether the PR touched a prompt or the golden set, and passes straight through if not.

## 4. Try it out

```bash
# The versioned registry
curl -s http://localhost:8000/prompts

# Classify with the active prompt
curl -s -X POST http://localhost:8000/classify -H "Content-Type: application/json" -d "{\"text\": \"I was charged twice and want a refund.\"}"

# Run the regression gate for the vague v1 prompt (it FAILS - 0/12).
# The body carries only the version - the cases come from the frozen golden set.
curl -s -X POST http://localhost:8000/regression-check -H "Content-Type: application/json" -d "{\"version\": \"classify@v1\"}"

# The CI gate from the shell - real model, 12 calls (exit code is the gate):
python regression_run.py classify@v3     # -> PASS 12/12, exit 0
python regression_run.py classify@v2     # -> FAIL  7/12, exit 1
python regression_run.py classify@v999   # -> refuses,    exit 2  (no such prompt)
                                         #    exit 3 = could not score (no key / model unreachable)
```

The **notebook** (`week15_notebook.ipynb`) walks every API endpoint twice - an executable `!curl` cell and
the same call in Python - then reproduces the failure modes in-process, scoring with the same real
model (it reads your `.env` key). The
**browser UI** (`index.html`) drives classify, the gate, the registry, and a **Compare All Versions**
view that lays every version's answer to every golden case out side by side.

## 5. What the gate actually scores (and why v1 and v2 both fail)

This is the part worth slowing down on, because it is the part people get wrong.

The gate scores **`llm.complete`** — the model's raw answer — not `llm.classify`. `/classify`
normalises that answer onto the four intents before returning it, so the endpoint is forgiving.
The gate is not, and that asymmetry is deliberate:

| | `POST /classify` | the regression gate |
|---|---|---|
| scores | normalised label | the **raw** answer |
| unknown tag | refused, HTTP **404** | refused: `/regression-check` **404**, `regression_run.py` exit **2** |
| job | serve the caller | refuse to let a broken contract merge |

Run the three versions and read the per-case answers, not just the score:

| version | score | *"I was charged twice…"* | *"The app crashes…"* | *"I cannot log in…"* |
|---|---|---|---|---|
| `classify@v1` | **0/12 FAIL** | `billing_duplicate_charge`\* | `bug report` | `login issue after password reset`\* |
| `classify@v2` | **7/12 FAIL** | `billing` | `technical issue` | `account` |
| `classify@v3` | **12/12 PASS** | `billing` | `technical` | `account` |

\* v1's wording is the model's own, so it changes between runs. An earlier run answered
`billing_issue_double_charge` and `authentication / login issue` for the same two messages. That is one
more cost of a prompt that names no labels: the answers are not even stable. They are never one of the four.

The model understood every message under all three prompts. **None of that is a comprehension
failure.** v1 never names the four categories, so there is no closed set to snap to and the model
invents its own labels. v2 names four categories, but two of them drifted from the contract:
it offers *"technical issue"* and *"general question"*, and the model answers with exactly the words
it was offered. Billing and account still come back clean, which is what makes v2 dangerous: 7/12
reads like "nearly there", and every wrong answer looks right to a human. Only v3 names the
contract's own four words and says *"return ONLY one word"*.

That is what makes this worth gating: the most common way a prompt change breaks in production is
not that the model gets dumber, it is that the output contract quietly stops holding while every
answer still *looks* right to a human reading the logs. A gate that normalised before scoring would
map `technical issue` → `technical` and `general question` → `other`, pass v2 at 12/12, and catch none
of it.

## 5b. Other failure modes

### a) Unknown prompt version
`app/registry.py:resolve` refuses a version that does not exist: `POST /classify` and
`POST /regression-check` answer **404** before any model call, and `python regression_run.py classify@v999`
exits **2**. It never swaps in the active version - serving a different prompt from the one asked for,
and stamping that prompt's SHA on the answer, is exactly the silent change this package exists to stop.
Leave `version` out entirely and you get the active version. A version must also be *shaped* like one -
`name@vN`, the same pattern the CI workflow checks - because the tag becomes part of a file path: without
that check, `{"version": "../requirements"}` would read `requirements.txt` and send it to the model as a
prompt. Anything else is refused the same way, before it touches disk. A misconfigured
`ACTIVE_PROMPT_VERSION` stops the server at startup (and `python regression_run.py` with exit 3),
exactly like a missing key.

### b) Golden set edited inside a prompt PR
Every report stamps `golden_set_hash`. If the hash changed in the same PR that changed the prompt, the comparison is meaningless — the PR template requires the hash to be unchanged.

## 6. Run the tests

```bash
pytest -q          # 19 passed, no key, no network - a stand-in model (tests/stub_model.py)
```

| Test group | Pins |
|---|---|
| `test_health_*`, `test_prompts_registry_*` | health surfaces the active version + SHA; exactly one active version |
| `test_registry_refuses_an_unknown_version` | an unknown tag is refused (never swapped), and so is a path posing as a tag (`../requirements`); no tag = the active version |
| `test_gate_*` (2) | gate passes at/above threshold, fails below; an empty set never passes |
| `test_golden_set_hash_pins_the_shipped_set` | the real golden-set hash `d129cfceacdf`, 12 cases, and the `0.8` threshold every report is judged against |
| `test_report_names_the_prompt_it_actually_ran` | the report names the prompt it scored, next to that prompt's SHA; an unknown tag is refused |
| `test_classify_*` (2) | endpoint stamps version + SHA; an unknown or path-shaped version → 404; empty or blank text → 422; whole-word normalisation |
| `test_regression_check_takes_a_version_and_nothing_else` | the gate's body is `{version}`; `{}` scores the active prompt, no body at all is a 422, an unknown or path-shaped version a 404 |
| `test_prompt_shas_are_stable` | the three prompt SHAs, pinned: `5e1a36d65bd9` / `e6517c9de202` / `69993730133f` |
| `test_v1_and_v2_fail_in_different_ways` | both understand the message; v1 invents a label, v2 echoes its drifted wording (`technical issue`) |
| `test_cli_gate_refuses_an_unknown_tag` | `regression_run.py classify@v999` exits **2**, never a green gate; two tags at once is a usage error |
| `test_cli_gate_exit_codes_are_the_gate` | exit 0 on PASS, 1 on FAIL, 3 when the model is unreachable or there is no key |
| `test_settings_refuse_values_that_break_the_app` | an `ACTIVE_PROMPT_VERSION` with no prompt file (or shaped like a path), or a zero timeout, stops the app at startup |
| `test_empty_completion_is_a_failure_not_an_intent` | an empty model answer is a failed call - 502 from `/classify`, exit 3 from the gate - never a confident `other` or a wrong label |
| `test_the_scanner_has_teeth` | the key patterns match a real credential and skip the placeholder |
| `test_env_is_never_tracked_by_git` | your own `.env` is fine and expected; a committed one is not |
| `test_no_live_keys_in_shipped_files` | no live-format key in anything git would ship (gitignored files are skipped, everything else is scanned) |

The demo is the **live server** (`uvicorn app.main:app`) driven through the browser UI; `WebUI_classify.png`,
`WebUI_regression_pass.png`, `WebUI_regression_fail.png` and `WebUI_compare_versions.png` show what
that looks like.

## 7. Where this goes next

- **ReliabilityKit** folds this exact gate into the capstone reliability toolkit — `/upgrade-check` is the same frozen-set pattern applied to a model swap instead of a prompt swap.
- **CostGuard** reuses this frozen-set gate for cost: a cheaper routed model — or a leaner routing prompt — must clear the same bar before any traffic reaches it.
- **Capstone hardening** records the prompt-versioning log as a required reliability artifact.

## 8. Decisions

- **Prompts are files, not database rows.** Files diff in a PR and version with the code, so a prompt change goes through the same review and tag flow as a deploy; a DB-backed prompt store hides the change from code review entirely.
- **The gate scores with the real model; only the unit tests use a stand-in.** A stand-in can only repeat what you told it the model does, so it can never tell you a prompt change broke something you did not anticipate. So `regression_run.py`, `/regression-check` and the notebook all pass `llm.complete`. `tests/stub_model.py` exists so `pytest` checks the wiring (exit codes, hashes, the gate arithmetic) with no key and no network; the injection seam (`predict`) is the same in both. The cost is a key in CI and 12 calls per prompt gated.
- **Threshold blocks; it does not auto-promote.** A green gate means the change is *allowed*, not *applied* — `ACTIVE_PROMPT_VERSION` is still a deliberate config change (and a restart - settings are read once), because promotion is a human decision even when the numbers are good.
