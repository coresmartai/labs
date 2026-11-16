# WorkbenchAI - Week 13

**Applied GenAI & Agentic AI Engineering Course - Streaming Developer UI + Feedback Loop**

A streaming chat backend (SSE) that emits *typed* frames - tokens, citations, tool traces, and approval gates - wired to a browser UI, plus the feedback loop that turns a user's thumbs-down or correction into a BreakRAG-shaped eval case.

## Patterns

| Pattern | Where it lives | Entry point |
|---|---|---|
| Structured SSE streaming (4 frame types over one connection) | `app/main.py` `_event_stream` | `POST /chat/stream` |
| Human-in-the-loop approval gate | `app/main.py` `approve` + `app/tools.py` `APPROVAL_REQUIRED` | `POST /approve` |
| Online → offline feedback loop | `app/feedback.py` | `POST /feedback` → `eval_signals.jsonl` |

## 1. Project layout

```
./
├── app/
│   ├── __init__.py
│   ├── config.py            ← typed Settings; pinned model, DB paths, required API key
│   ├── schemas.py           ← stream-frame contracts + feedback/eval models + per-tool input/output models
│   ├── llm.py               ← stream_turn - one model turn, tool-aware, live call to the OpenAI SDK
│   ├── tools.py             ← search_runbook (read-only) + restart_service (gated); TOOLS registry
│   ├── feedback.py          ← sqlite3 writer + the eval-signal bridge to BreakRAG
│   └── main.py              ← FastAPI routes + the multi-turn tool-calling SSE generator
├── runbooks/                 ← the real corpus search_runbook searches (4 markdown files)
├── tests/
│   ├── __init__.py
│   ├── conftest.py          ← env-stub fixture; no key, no network, tmp DB
│   └── test_endpoint.py     ← smoke + contract tests for the full app
├── web/                     ← the React UI source (Vite + React) - the portfolio piece
│   ├── package.json
│   ├── package-lock.json    ← exact dependency tree (committed)
│   ├── vite.config.js       ← builds into ../dist; dev server proxies the API to :8000
│   ├── index.html           ← Vite entry point
│   └── src/
│       ├── main.jsx
│       ├── App.jsx
│       ├── index.css        ← design tokens + layout
│       ├── components/      ← Header, AskPanel, OutputPane, LogsPane, AnswerText, CitationCard,
│       │                       ToolTraceRow, ApprovalBox, FeedbackForm, LoopCounters
│       ├── hooks/            ← useHealth, useChatStream, useApprove, useFeedback, useLogs
│       └── lib/format.js
├── dist/                    ← `npm run build` output; served by FastAPI at `/` (git-ignored)
├── feedback.db              ← SQLite feedback store - created on first run (git-ignored)
├── eval_signals.jsonl       ← BreakRAG-shaped eval cases - created on first run (git-ignored)
├── week13_notebook.ipynb    ← curl + requests walkthrough of every endpoint
├── WebUI.png                ← UI
├── requirements.txt
├── pytest.ini               ← pytest config; silences a library deprecation warning
├── .env.example
├── .gitignore
└── README.md
```

## 2. What this app does

- Streams an answer token-by-token over SSE, interleaving **citation** cards and **tool-trace** rows as they happen.
- Renders a **human approval gate** in the UI: a side-effecting tool (`restart_service`) pauses until a human approves it.
- Collects **feedback** (thumbs up/down + correction) and writes it to a SQLite database.
- **Closes the eval loop**: a thumbs-down or a correction appends a BreakRAG-shaped golden case to `eval_signals.jsonl`.

## 3. Setup (5 min)

The UI is a React app (Vite build); build it once, then run the Python backend, which serves the
built files:

```bash
# 1. Build the React UI
cd web
npm install
npm run build                                       # outputs to ../dist
cd ..

# 2. Run the backend
python -m venv .venv && .venv\Scripts\activate     # Windows
pip install -r requirements.txt
copy .env.example .env                              # then set OPENAI_API_KEY
uvicorn app.main:app --reload
```

Open `http://localhost:8000`. The health chip should read `Online · gpt-5.4-mini-2026-03-17`.

**Frontend development:** `cd web && npm run dev` starts the Vite dev server (hot reload) on
`http://localhost:5173`, proxying API calls to the FastAPI backend on `:8000` (start that first).
Rebuild with `npm run build` before relying on the FastAPI-served copy at `:8000` again.

**A real `OPENAI_API_KEY` is required** - the server calls the live SDK on every `/chat/stream` request; there is no offline fallback. The open-source path is the same code: point an OpenAI-compatible `base_url` at a self-hosted Llama 3 (Ollama / vLLM) in `app/llm.py`.

## 4. Try it out

Check the server is up (returns the pinned model):

```bash
curl -s http://localhost:8000/health
```

Stream a chat (note `-N` to disable buffering so frames arrive live):

```bash
curl -s -N -X POST http://localhost:8000/chat/stream -H "Content-Type: application/json" -d "{\"question\": \"payments-worker is wedged on a poison message and needs a restart\"}"
```

Approve the parked action. The id below is a throwaway - it was never issued, so it returns
**404**; swap in the real `action_id` from the `approval_required` frame to see the tool run:

```bash
curl -s -X POST http://localhost:8000/approve -H "Content-Type: application/json" -d "{\"action_id\": \"f4655181a0ef\", \"decision\": \"approve\"}"
```

Submit a thumbs-down with a correction (queues an eval signal):

```bash
curl -s -X POST http://localhost:8000/feedback -H "Content-Type: application/json" -d "{\"message_id\": \"m1\", \"question\": \"billing-api down\", \"answer\": \"Clear logs [1].\", \"rating\": \"down\", \"correction\": \"It was a core dump.\"}"
```

Prove the loop fired - the two read-only windows. `/feedback/recent` shows the online row in `feedback.db`; `/eval/signals` shows the queued BreakRAG-shaped case appended to `eval_signals.jsonl`:

```bash
curl -s http://localhost:8000/feedback/recent
curl -s http://localhost:8000/eval/signals
```

### Notebook
`week13_notebook.ipynb` runs all of the above with `requests` and explains each frame type.

### Browser UI
The React app in `web/` is the deliverable. It drives the real endpoints: streaming answer pane, citation cards, tool-trace accordion, approval buttons, feedback form, and a feedback-loop counter.

![WorkbenchAI UI](WebUI.png)

## 5. Failure modes - try these yourself

Each of these is a **small, revertible edit**. (a) is one line; (b) and (c) are a little more -
(b) also wants `feedback.db` deleted, and (c) replaces a short block. The point is to see the
failure, not to read about it.

> The video's third failure beat is the 404 gate (an approve for an action it never issued),
> shown from the notebook rather than as an edit. (c) below is the same lesson from the other
> direction: what it looks like when the gate is not there at all.

### a) SSE line-buffer split is wrong → garbled frames
In `ask()` in `web/src/hooks/useChatStream.js`, delete `buf = lines.pop() ?? ''`. Without it `buf` is never trimmed, so
two things go wrong at once: the incomplete tail is processed as if it were a whole frame -
`JSON.parse` fails on it, and `catch { continue }` swallows that error, so the frame is silently
dropped rather than raising - and every earlier line is re-split and re-processed on each read.
The visible symptom is badly duplicated text, never an exception in the console. *(Variant: `buf = '';` silently drops split
frames.)* Run `npm run dev` in `web/` while you try this - the dev server hot-reloads on save.
**Revert:** restore the line.

### b) Feedback POST 500s → the table was never created
Comment out `fb_store.init_db()` in `lifespan` (`app/main.py`), delete `feedback.db`, restart, and
submit feedback. `/feedback` returns **500** and the terminal shows
`sqlite3.OperationalError: no such table: feedback`. **`/feedback` deliberately does not catch this** -
a swallowed exception would hide a broken feedback loop behind a 200. **Revert:** restore the call,
restart, resubmit - the row lands.

### c) Side effect fires before approval
In `_event_stream`, replace the "park the action" branch with
`execute_tool("restart_service", {"service": "billing-api"})`. The service restarts the instant the
model asks - no approval box, no human. **Revert:** put the gate back; the amber box returns. The test
`test_stream_never_executes_side_effecting_tool` pins this.

## 6. Run the tests

```bash
pytest -q
```

**10 passed**, in under a second - no GPU, no network, no real API key. `conftest.py` stubs the
environment, monkeypatches `stream_turn` to a deterministic fake model turn, and redirects the
DB and the eval-signals file into a tmp dir - `search_runbook`, `restart_service`, and
`execute_tool` still run for real underneath the mock.

| Test | Pins |
|---|---|
| `test_health` | `/health` returns `ok` + the pinned model id |
| `test_empty_question_rejected` | empty question → 422 before streaming |
| `test_stream_emits_all_frame_types` | tool_call + token + citation + approval_required + done all present, `[DONE]` last |
| `test_stream_skips_tools_for_unrelated_question` | tool calls are model-driven: an off-topic question emits only `token` + `done`, no tool_call/approval_required |
| `test_stream_never_executes_side_effecting_tool` | only `search_runbook` runs inline; the restart is parked, never executed |
| `test_approve_executes_once_deny_executes_nothing` | deny runs nothing; the action is consumed (no double-execute → 404) |
| `test_approve_runs_the_tool` | the approve path executes `restart_service` once |
| `test_unknown_tool_returns_error_envelope` | the dispatcher returns `{success: False}`, never an exception |
| `test_feedback_down_queues_eval_signal` | a thumbs-down writes a BreakRAG-shaped signal with the citation markers |
| `test_feedback_up_does_not_queue_signal` | a thumbs-up stores a row but queues no eval case |

## 7. Extending this

WorkbenchAI is not a finished product - it's the surface and the loop other work attaches to:

- The signal it already persists online (thumbs-down rate, from `feedback.db`) is exactly what a real deployment would put behind observability. Approval denials are logged but never stored, so a denial rate needs one more write before it can be graphed - the shape is there, the sink isn't.
- The same online metrics are what a cost-aware router would watch before trusting a cheaper model - the feedback loop is the thing that tells you whether quality held, not just whether the swap saved money.
- The React app is built to be the portfolio frontend on its own: every control hits a real route, and a reviewer can drive it end to end without you narrating it.

## 8. Design decisions

### What this is **not**

Two things this code does *not* do, stated plainly so you don't copy a pattern that isn't here:

- **The tool schedule is not fixed.** The model gets a real OpenAI function-calling catalog
  (`tool_catalog_for_model()`) and decides per question whether to call `search_runbook`, how many
  times, and whether the evidence warrants proposing `restart_service` at all - an unrelated question
  gets zero tool calls. What's fixed is not the schedule, it's the **transport and the gate**: the
  typed frames the UI consumes, and `restart_service` being parked as a `PendingAction` the instant
  the model asks for it - `execute_tool()` is never called for it inside `_event_stream`. The only
  path that can run it is `/approve`.
- **`_PENDING` is an in-memory dict, by design.** A restart forgets every parked action, and it does
  not survive across workers. The production shape is a row in a table; a dict is enough to teach the
  gate, and swapping it is not the lesson.

Also worth knowing: `/approve` has a `400 action is not an approval-gated tool` branch that is
currently **unreachable** - only `APPROVAL_REQUIRED` tools are ever parked. It stays as a guard, so
that if a future change parks an ungated tool, `/approve` refuses to be its executor rather than
quietly becoming a generic remote-tool-call endpoint.

### Decisions

- **SSE, not WebSockets.** An LLM answer is one-directional (server talks, browser listens) and SSE rides plain HTTP with no extra infra. We did not use WebSockets because their bidirectional, stateful channel buys nothing here and costs operational complexity.
- **`fetch` + reader, not the native `EventSource`.** A chat request needs a POST body, and `EventSource` only does GET with no body or custom headers. We read the stream with `fetch()` + `response.body.getReader()` and a manual line buffer instead. The trade: `EventSource`'s automatic reconnection goes with it - this manual reader does not reconnect, so a dropped stream surfaces as a visible error rather than silently resuming.
- **One stream, four typed frames - not four endpoints.** Tokens, citations, traces, and approvals share a single SSE connection and a typed `type` discriminator. We did not split them into separate calls because the UI needs them interleaved in causal order, and one connection keeps ordering trivial.
- **Approval gate lives server-side; the UI only renders it.** The backend parks the action and is the sole executor on `/approve`. We did not let the browser "decide and call the tool" because a client-side gate is not a security control - anyone can skip it. Note the scope: `/approve` itself is unauthenticated here, so any caller holding an `action_id` can decide. In a real deployment the action would be scoped to a session and the decision authorised; the lesson in this build is only that the *server*, not the browser, owns the gate.
- **stdlib `sqlite3`, no ORM.** The feedback store is a single table; an ORM or a database server would add dependencies without teaching anything. The lesson is the online→offline bridge, not persistence tooling.
- **Three real builds, not a shared app.** The streaming shell, the trust layer, and this integrated build are independently-runnable apps - each one's code, tests, and README describe exactly what that build does, nothing more.
