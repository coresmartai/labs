"""The secret that must never ship.

A credential belongs in your own `.env`, and `.env` belongs in `.gitignore`. This
guard is a test rather than a gitignore line alone, because a gitignore only protects
the repo - it does nothing about the zip we hand a student.

Note what it checks and what it deliberately does not. Setup step 3 tells you to create
your own `.env`. A local, untracked `.env` is the correct state for a working machine,
so a test that failed on its mere existence would fail for everyone who followed the
README. What must never happen is that `.env` becomes *tracked*, or that a live-format
credential appears in a file we ship. Those are the two assertions.

    test_env_is_never_tracked_by_git    - `.env` is gitignored and not in the index
    test_no_live_keys_in_shipped_files  - no live credential in anything we ship

This build ships no CI pipeline - the companion CI/CD build is where that lives, and
there this same test runs in the `test` job, so a leaked key blocks the deploy for
exactly the reason a failing eval does: the pipeline is where policy belongs. Here it
is a plain `pytest -q` check, which is why the packaging step matters (see above): a
green suite proves nothing about a file the scan is configured to skip.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "node_modules"}
_API_KEY = re.compile(r"sk-[A-Za-z0-9]{20,}")
_REDIS_URL = re.compile(r"redis://[^:\s]+:[^@\s]+@")
#: Suffixes worth reading. `.log` earns its place the hard way: a run log is exactly
#: where a leaked broker URL lands, and an extension-less file ("celeray logs") was
#: being scanned while uvicorn.log - which held a real password - was not.
_TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".yml", ".yaml", ".html", ".ipynb",
                  ".cfg", ".ini", ".toml", ".example", ".log", ""}


def _git(*args: str) -> str | None:
    """Run a git command inside ROOT. Returns None when git or the repo is unavailable."""
    try:
        out = subprocess.run(("git", *args), cwd=ROOT, capture_output=True, text=True)
    except (OSError, ValueError):
        return None
    return out.stdout if out.returncode == 0 else None


def _shipped_files():
    """Every file we would hand a student, minus their own untracked `.env`."""
    here = Path(__file__).resolve()
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.resolve() == here:   # this file states the patterns
            continue
        if _SKIP_DIRS.intersection(path.relative_to(ROOT).parts):
            continue
        if path.name == ".env":        # the student's own key - gitignored, checked below
            continue
        yield path


def test_env_is_never_tracked_by_git():
    """`.env` may exist locally; it may never be committed."""
    gitignore = ROOT / ".gitignore"
    assert gitignore.exists(), ".gitignore is missing - .env would be committable"
    lines = {line.strip() for line in gitignore.read_text(encoding="utf-8").splitlines()}
    assert ".env" in lines, ".gitignore must list `.env`"

    tracked = _git("ls-files", "--", ".env")
    if tracked is None:
        return                                  # no git here (zip download) - gitignore is the guard
    assert not tracked.strip(), "`.env` is tracked by git - remove it with `git rm --cached .env`"


def test_no_live_keys_in_shipped_files():
    """No live-format credential in any file that ships - `.env.example` uses placeholders."""
    findings: list[str] = []
    for path in _shipped_files():
        rel = path.relative_to(ROOT).as_posix()
        if path.name.startswith(".env.") and path.name != ".env.example":
            findings.append(f"{rel}: only .env.example may ship - no other .env.* variant")
            continue
        if path.suffix.lower() not in _TEXT_SUFFIXES:
            continue
        try:
            body = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if _API_KEY.search(body):
            findings.append(f"{rel}: live-format OpenAI key")
        if _REDIS_URL.search(body):
            findings.append(f"{rel}: credentialed redis:// URL")
    assert not findings, "secrets found in the shipped tree:\n  " + "\n  ".join(findings)
