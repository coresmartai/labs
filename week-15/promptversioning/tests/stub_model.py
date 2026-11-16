"""A deterministic stand-in for the model - for the unit tests ONLY.

The gate itself (`regression_run.py`, `/regression-check`, the notebook) always scores with the
real pinned model, because a stand-in can only ever repeat what we believe the model does. This
one exists so `pytest` checks the WIRING - exit codes, hashes, the gate arithmetic - with no key
and no network. It scores each prompt the way the live model did - 0/12, 7/12, 12/12 - and
gives v2's and v3's answers word for word; v1's invented labels are stand-ins (see below).
"""
from __future__ import annotations

import re

from app.llm import _INTENTS

_RULES = {
    "billing": ("charge", "charged", "refund", "invoice", "bill", "billed", "payment"),
    "technical": ("crash", "crashes", "error", "bug", "load", "broken", "500"),
    "account": ("log in", "login", "log-in", "password", "account", "email"),
}


def _keyword_match(text: str) -> list[str]:
    """Which intents the message's own words point at - the stand-in's 'understanding'."""
    low = text.lower()
    return [intent for intent, keywords in _RULES.items() if any(k in low for k in keywords)]


# One invented label per intent, for a prompt that names no labels at all (v1). These are
# representative, not quoted: the live model words each answer its own way, message by message
# and run by run. The gate depends only on none of them being one of the four; the tests also
# pin "bug report", the crash-case label, because that one is what the live model really said.
_INVENTED = {"billing": "billing_issue", "technical": "bug report",
             "account": "account management", "other": "general inquiry"}


def _offered_labels(low_template: str) -> list[str]:
    """The labels the prompt offers the model, in the prompt's OWN words. [] if it names none.

    Two ways a prompt can offer them - inline ("into a category: a, b, or c.") or one per
    line ("  billing    (charges, refunds...)"). Whatever words the prompt uses, the model
    uses back; that is the whole mechanism this gate exists to catch.
    """
    inline = re.search(r"category:[ \t]*([^.\n]+)", low_template)
    if inline:
        return [w.strip() for w in re.split(r",|\bor\b", inline.group(1)) if w.strip()]
    return re.findall(r"^[ \t]+([a-z]+)[ \t]+\(", low_template, re.M)


def stub_predict(text: str, template: str) -> str:
    """A deterministic stand-in for a real model, driven by what the PROMPT actually says.

    It does what the live model was observed to do with each prompt: it answers with the
    words the prompt OFFERED for the right label.

      offers no labels            -> there is no closed set to snap to, so it invents its own
                                     label ("bug report"). Not one of the four.
      offers labels, some drifted -> it echoes the prompt's wording. v2 offers "technical
                                     issue" and "general question", so those come back verbatim
                                     - right meaning, not a label the contract accepts.
      offers exactly the four     -> it answers with the contract's own word.

    Note what is NOT happening here: the stub never decides that a version "should" fail. It
    understands every message the same way under all three prompts. What changes is the
    WORD it answers with - and the word is what the gate scores, because the word is what
    the caller has to parse. That is the most common way a real prompt change breaks: the
    model still understands the task, and the output contract quietly stops holding.
    """
    offered = _offered_labels(template.lower())
    matches = _keyword_match(text)
    label = matches[0] if len(matches) == 1 else "other"

    if not offered:
        return _INVENTED[label]
    # the prompt's own word for this label: the phrase that starts with it - and for
    # "other", the one phrase that starts with none of the three named intents
    for phrase in offered:
        first = phrase.split()[0]
        if first == label or (label == "other" and first not in _INTENTS):
            return phrase
    return label
