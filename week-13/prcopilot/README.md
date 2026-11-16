# PRCopilot - Week 13, Project 26

A pull-request review assistant on the WorkbenchAI shell. It reads one pull
request (PR 142, "Retry payment capture with exponential backoff"), streams a
review with line-anchored citations into the diff, shows every tool call it
made, and proposes review comments that a human must approve before they post.

Fill in every line marked `TODO(you)` before you submit.

- Demo video (2 to 4 minutes, unlisted link): TODO(you)
- Name and cohort: TODO(you)

## 1. Layout

```
app/
  config.py     settings (.env), including PENDING_TTL_SECONDS
  schemas.py    every request, response and frame shape
  llm.py        stream_turn: one model turn, the only place the SDK is called
  tools.py      list_changed_files, read_diff, read_file, post_review_comment
  feedback.py   SQLite feedback + decisions, eval signals, metrics
  main.py       /chat/stream, /approve, /feedback, /metrics, the tool loop
pr/
  PR-142.json   pull request metadata
  PR-142.diff   the unified diff under review
  repo/         the head snapshot read_file may read (and nothing else)
tests/
  test_endpoint.py  WorkbenchAI contract tests (pass on the starter)
  test_tasks.py     the five task groups (fail on the starter)
web/            React + Vite UI, builds into dist/
```

## 2. Setup (Git Bash on Windows, Terminal on macOS)

Python 3.12 and Node 20 or newer.

```bash
python -m venv .venv
source .venv/Scripts/activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # then put your real key in .env
cd web && npm install && npm run build && cd ..
python -m pytest -q
uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000. Try "Review PR 142 and flag anything that should
block the merge."

## 3. The five tasks

| # | Task | Where | Marks |
|---|---|---|---|
| 1 | `read_file` refuses any path outside `pr/repo/` | `app/tools.py` | 4 |
| 2 | Citation `source` is `path#Lstart-Lend` for each diff hunk | `app/main.py` | 3 |
| 3 | A pending action older than `PENDING_TTL_SECONDS` returns 410 and is dropped | `app/main.py` | 4 |
| 4 | The `done` frame carries `truncated`, and the UI says so | `app/main.py`, `web/src` | 3 |
| 5 | Decisions are stored; a denial with a reason queues an eval signal; `GET /metrics` | `app/feedback.py`, `app/main.py`, `web/src` | 4 |
| | Memo, README and demo | this file, `MEMO.md` | 2 |

Each task's location is marked `TODO(TASK n)` in the code. On the starter,
`pytest -q` shows 12 passed and 11 failed (the task tests). When you are
done it must show **23 passed**. Do not edit `tests/`.

## 4. Decisions I made

TODO(you): three to six bullets. For each task, one sentence on a choice you
made and the alternative you rejected. Example shape: "TTL is checked at
/approve, not by a background sweeper, because a sweeper adds a thread for no
gain at this scale."

## 5. What this does not do

- `/approve` is unauthenticated. Anyone who can reach the port can approve.
- Pending actions live in one process's memory. A restart loses them; two
  workers would not share them.
- `post_review_comment` writes to an in-memory list, not GitHub.

TODO(you): add anything your build still does not do.

## 6. AI assistance

TODO(you): which tools you used, for which parts, and one place where you
rejected or corrected what the assistant produced.
