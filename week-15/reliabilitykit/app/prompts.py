"""Versioned prompt registry - prompts are code, and a prompt change is a deployment.

Every prompt carries a version tag and a content SHA. The SHA is what the regression
CI keys off: if the text changes, the SHA changes, and the gate must re-run before the
new version can become `active`. `app/config.py:prompt_version` selects which version
the running server uses, so the deployed prompt is never a mystery.
"""
from __future__ import annotations

import hashlib
import logging

logger = logging.getLogger(__name__)


def _sha(text: str) -> str:
    """First 12 hex chars of the SHA-256 of the prompt text - stable, short, diff-able."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


# name -> { version -> template }. Old versions are kept on purpose: a rollback is
# just selecting an earlier key, no code change required.
_TEMPLATES: dict[str, dict[str, str]] = {
    "extract": {
        # v1 and v2 are kept so a rollback has somewhere to go. They are WEAK prompts -
        # that is the point of the version ladder - but every version must still render a
        # usable prompt: a rollback that silently drops the incident text is not a
        # rollback, it is a second outage on top of the first.
        "v1": (
            "Extract fields from the text. Return JSON.\n\n{text}"
        ),
        "v2": (
            "Extract a summary and severity from the incident text below. "
            "Return JSON with keys summary, severity, action_required.\n\n"
            "Incident text:\n{text}"
        ),
        "v3": (
            "You extract structured fields from an incident report.\n"
            "Return ONLY a JSON object with exactly these keys:\n"
            '  "summary": one sentence, plain language;\n'
            '  "severity": one of "low", "medium", "high", "critical";\n'
            '  "action_required": boolean.\n'
            "Do not add prose before or after the JSON.\n\n"
            "Incident text:\n{text}"
        ),
    }
}


def registry() -> list[dict[str, str | bool]]:
    """Flat view of every prompt version with its SHA and active flag.

    `active` is read from settings at call time so the /prompts endpoint and the
    health chip never disagree about which version is live.
    """
    from app.config import get_settings

    active = get_settings().prompt_version
    rows: list[dict[str, str | bool]] = []
    for name, versions in _TEMPLATES.items():
        for version, template in versions.items():
            tag = f"{name}@{version}"
            rows.append({"tag": tag, "sha": _sha(template), "active": tag == active})
    return rows


class UnknownPromptVersion(LookupError):
    """A `name@version` tag with no template behind it. Refused - never swapped for another."""

    def __init__(self, tag: str):
        super().__init__(f"unknown prompt version: {tag}")
        self.tag = tag


def resolve_tag(version_tag: str) -> str:
    """The tag that will be served - and it is always `version_tag` itself, or an error.

    An unknown tag is REFUSED, never swapped for another version. Serving a different prompt
    from the one configured, and stamping that prompt's SHA on the result, is exactly the
    silent change prompt versioning exists to stop - so it raises `UnknownPromptVersion`.
    A misconfigured PROMPT_VERSION is caught at startup (see `app/config.py`), not per request.
    """
    name, _, version = version_tag.partition("@")
    if version not in _TEMPLATES.get(name, {}):
        logger.warning("Unknown prompt version %r - refused", version_tag)
        raise UnknownPromptVersion(version_tag)
    return version_tag


def sha_for(version_tag: str) -> str:
    """SHA (first 12 hex) of the template a `name@version` tag renders. Raises if unknown."""
    name, _, version = resolve_tag(version_tag).partition("@")
    return _sha(_TEMPLATES[name][version])


def get_prompt(version_tag: str, **kwargs: str) -> str:
    """Render the prompt for a `name@version` tag. Raises `UnknownPromptVersion` if unknown."""
    name, _, version = resolve_tag(version_tag).partition("@")
    return _TEMPLATES[name][version].format(**kwargs)
