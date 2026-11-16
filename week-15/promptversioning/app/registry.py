"""Prompt registry backed by files on disk - so prompts live in Git and diff like code.

Each version is a file: `prompts/classify@v1.txt`, `classify@v2.txt`, ... A PR that
changes a prompt is therefore a normal file diff a reviewer can read - and the file the CI
gate runs on - while the content SHA stamped on every answer changes with the text.
"""
from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)


def _root(prompts_dir: str | None = None) -> Path:
    if prompts_dir is None:
        from app.config import get_settings

        prompts_dir = get_settings().prompts_dir
    return Path(__file__).parent.parent / prompts_dir


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


# A tag is `name@vN` and nothing else - the same pattern the CI workflow enforces. The tag is
# joined onto a path, so this is what stops "../requirements" (or an absolute path) from
# reading a file outside prompts/ and sending it to the model as if it were a prompt.
_TAG_PATTERN = re.compile(r"[A-Za-z0-9_-]+@v[0-9]+")


def list_versions() -> list[tuple[str, str]]:
    """Every `tag` and its SHA, sorted by tag. A tag is the filename without `.txt`.

    Only `name@vN` files are versions - a stray `notes.txt` is not listed, so the registry
    never shows a tag that `resolve` would refuse.
    """
    out: list[tuple[str, str]] = []
    for f in sorted(_root().glob("*.txt")):
        if _TAG_PATTERN.fullmatch(f.stem):
            out.append((f.stem, _sha(f.read_text(encoding="utf-8"))))
    return out


def exists(tag: str, prompts_dir: str | None = None) -> bool:
    """True if `tag` is shaped `name@vN` and its prompt file is on disk.

    `prompts_dir` lets settings validation ask before settings exist (see `app/config.py`).
    """
    return bool(_TAG_PATTERN.fullmatch(tag)) and (_root(prompts_dir) / f"{tag}.txt").exists()


class UnknownPromptVersion(LookupError):
    """Not a `name@vN` tag, or no such file. `/classify` and `/regression-check` answer 404."""

    def __init__(self, tag: str):
        super().__init__(f"unknown prompt version: {tag}")
        self.tag = tag


def resolve(tag: str | None) -> str:
    """Return the tag to serve: `tag` if it exists on disk, the active version if none was given.

    A tag that was given but does not exist raises `UnknownPromptVersion` - it is never quietly
    swapped for another prompt. Serving a different prompt from the one asked for, and stamping
    its SHA on the answer, is exactly the silent change this package exists to stop. So is a
    "tag" that is really a path: anything not shaped `name@vN` is refused before it touches disk.
    """
    from app.config import get_settings

    tag = tag or get_settings().active_prompt_version
    if not exists(tag):
        logger.warning("Unknown prompt version %r - refused", tag)
        raise UnknownPromptVersion(tag)
    return tag


def get_template(tag: str | None) -> str:
    """Load one prompt version. Raises `UnknownPromptVersion` if it does not exist."""
    path = _root() / f"{resolve(tag)}.txt"
    return path.read_text(encoding="utf-8")


def sha(tag: str) -> str:
    return _sha(get_template(tag))
