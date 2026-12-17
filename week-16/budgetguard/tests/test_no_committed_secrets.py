"""The secret that must never ship.

A live-format `OPENAI_API_KEY` must never be committed, and never sit in any file we ship.
Your own `.env` is the one place a real key belongs - and this guard deliberately skips it
(see below), so build a student zip from a clean clone or `git archive` (both leave out
untracked files), never by zipping a working folder.

The guard is a test rather than a `.gitignore` line because a gitignore only protects the
*repo*; it says nothing about a key pasted into a README or a notebook. But it takes its
cue FROM the gitignore, which is the one place that already records "this file is the
developer's own, not ours to ship":

  * a path git would ignore  -> skipped. `.env` is gitignored, so your own key is your
    own business and `pytest` stays green on a working machine.
  * everything else          -> scanned. The moment `.env` stops being ignored - someone
    removes the line, or a `.env.local` appears that no rule covers - it is shippable, so
    it gets scanned, and a live-format key fails the build.

"Live-format" here means the classic shape: `sk-` then 20+ letters and digits. Newer keys
with a hyphenated prefix (`sk-proj-...`) do not match this pattern.

  test_env_is_never_tracked_by_git   - `.env` is gitignored and not in the index
  test_the_scanner_has_teeth         - the patterns catch a classic key, not the placeholder
  test_no_live_keys_in_shipped_files - no live-format credential in anything we would ship
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "node_modules"}
_API_KEY = re.compile(r"sk-[A-Za-z0-9]{20,}")
_REDIS_URL = re.compile(r"redis://[^:\s]+:[^@\s]+@")
_TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".yml", ".yaml", ".html", ".ipynb",
                  ".cfg", ".ini", ".toml", ".example", ""}


def _git(*args: str, stdin: str | None = None) -> str | None:
    """Run a git command inside ROOT. Returns None when git or the repo is unavailable.

    Deliberately byte-mode, not `text=True`: on Windows, text mode rewrites the `\\n`
    separators we feed `check-ignore --stdin` into `\\r\\n`, so every path but the last
    arrives with a stray CR and matches nothing. The last (or only) path still matches, so
    a one-file test would pass - which is why this is spelled out here.
    """
    try:
        out = subprocess.run(("git", *args), cwd=ROOT,
                             input=stdin.encode("utf-8") if stdin is not None else None,
                             capture_output=True)
    except (OSError, ValueError):
        return None
    # check-ignore exits 1 for "nothing matched", which is a real answer, not a failure.
    if out.returncode not in (0, 1):
        return None
    return out.stdout.decode("utf-8", "replace")


def _ignored(paths: list[Path]) -> set[Path] | None:
    """The subset of `paths` git would refuse to commit. None when git cannot answer."""
    if not paths:
        return set()
    rel = [p.relative_to(ROOT).as_posix() for p in paths]
    out = _git("check-ignore", "--stdin", stdin="\n".join(rel))
    if out is None:
        return None
    return {ROOT / line.strip() for line in out.splitlines() if line.strip()}


def _shipped_files() -> list[Path]:
    """Every file we would hand a student: the tree, minus whatever git ignores."""
    here = Path(__file__).resolve()
    candidates = [
        p for p in ROOT.rglob("*")
        if p.is_file()
        and p.resolve() != here                                  # this file states the patterns
        and not _SKIP_DIRS.intersection(p.relative_to(ROOT).parts)
    ]
    ignored = _ignored(candidates)
    if ignored is None:
        # No git here (a zip download). Fall back to the one rule .gitignore would have
        # given us, so a student's own untracked `.env` does not fail their first test run.
        return [p for p in candidates if p.name != ".env"]
    return [p for p in candidates if p not in ignored]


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


def test_the_scanner_has_teeth():
    """A green guard means nothing unless the patterns actually match a credential.

    This pins both directions: a classic-shape key is caught, and the placeholder that
    `.env.example` ships is not - so the guard can stay on without crying wolf.
    """
    assert _API_KEY.search("OPENAI_API_KEY=sk-" + "A" * 40)
    assert _REDIS_URL.search("REDIS_URL=redis://user:s3cret@localhost:6379/0")
    assert not _API_KEY.search("OPENAI_API_KEY=sk-replace-me")
    assert not _REDIS_URL.search("REDIS_URL=redis://localhost:6379/0")


def test_no_live_keys_in_shipped_files():
    """No live-format key in any file git would ship - `.env.example` uses placeholders."""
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
