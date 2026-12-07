"""Task-complexity classifier - the routing key, as deterministic code.

Keyword rules are the simplest routing key: free, instant and reproducible - the same task lands
in the same tier every run. So the first pass is pure Python - cheap signals (length, whole-word
reasoning cues, whole-word simple-task cues), no LLM, no network. Rules cannot cover every
phrasing, so this is a starting point: a learned classifier (an LLM, classic ML or a small encoder
- README §7b) reads meaning better, and earns its place once it costs less than mis-routing.

The safety valve lives in the router: when confidence is low, we route UP a tier rather than
risk shipping a complex task to a model that can't do it. A wrong cheap answer is more
expensive than a right expensive one.
"""
from __future__ import annotations

import logging
import re

from lemminflect import getAllInflections, getAllInflectionsOOV

from app.config import get_settings
from app.schemas import Classification, TaskComplexity

logger = logging.getLogger(__name__)

# Reasoning cues -> the task needs planning / analysis / multi-step work -> COMPLEX.
_REASON_KW = (
    "analyze", "analyse", "compare", "design", "architect", "debug", "root cause", "root-cause",
    "step by step", "step-by-step", "plan", "strategy", "trade-off", "tradeoff", "evaluate",
    "why", "refactor", "optimize", "optimise", "investigate", "multi-step", "reason",
    "recommend", "diagnose",
)

# Simple-task cues -> mechanical, single-shot work an SLM handles well -> SIMPLE.
_SIMPLE_KW = (
    "classify", "extract", "translate", "label", "tag", "format",
    "spell", "capitalize", "capitalise", "one word", "one-word", "yes or no", "yes/no",
    "sentiment", "categorize", "categorise",
)


def _inflections(word: str, upos: tuple[str, ...] = ("VERB", "NOUN")) -> set[str]:
    """Every inflected form of `word` as a verb and as a noun - "analyze" -> "analyzes",
    "analyzed", "analyzing"; "plan" -> "planned"; "label" -> "labeled", "labelled".

    The forms come from LemmInflect's English dictionary; a word it does not list ("refactor",
    "timeout") gets its rule-based forms instead. Not a stemmer: a stemmer cuts "reasonable"
    down to "reason" and "formation" to "format", the exact false match a whole word avoids.
    """
    forms = {word}
    for pos in upos:
        found = getAllInflections(word, upos=pos) or getAllInflectionsOOV(word, upos=pos)
        forms.update(f.lower() for variants in found.values() for f in variants)
    return forms


def whole_words(cues: tuple[str, ...]) -> re.Pattern[str]:
    """Match a cue in any inflected form, only as a whole word - never inside another word.

    A bare substring test reads "reason" inside "reasonable" and "format" inside
    "information" - a high-confidence route to the wrong tier that the safety valve never sees.
    A multi-word cue is a noun phrase, so its last word takes noun forms only: "root cause" also
    matches "root causes", and "no space" matches "no spaces" but never "no spacing".
    """
    forms = set()
    for cue in cues:
        head, _, last = cue.rpartition(" ")
        if head:
            forms.update(f"{head} {f}" for f in _inflections(last, ("NOUN",)))
        else:
            forms.update(_inflections(last))
    alternatives = "|".join(re.escape(f) for f in sorted(forms))
    return re.compile(rf"\b(?:{alternatives})\b")


_REASON_RE = whole_words(_REASON_KW)
_SIMPLE_RE = whole_words(_SIMPLE_KW)


def classify(task: str) -> Classification:
    """Return the tier for a task, plus the confidence and the trigger that fired.

    Priority order (most decisive signal first):
      1. COMPLEX - a reasoning cue (and no simple-task cue), or the task is very long.
      2. MEDIUM  - both kinds of cue: keyword routing cannot tell which one is meant.
      3. SIMPLE  - a simple-task cue is present, or the task is short.
      4. MEDIUM  - everything else (the default middle tier).
    """
    settings = get_settings()
    t = task.lower()
    n = len(task)

    has_reason = _REASON_RE.search(t) is not None
    has_simple = _SIMPLE_RE.search(t) is not None

    # 1. COMPLEX - needs reasoning, or is long enough that it almost certainly does.
    if (has_reason and not has_simple) or n > settings.complex_min_chars:
        conf = 0.9 if (has_reason and n > settings.complex_min_chars) else 0.85
        reason = "reasoning cue" if has_reason else f"length > {settings.complex_min_chars} chars"
        logger.info("classify -> complex (%s)", reason)
        return Classification(complexity=TaskComplexity.COMPLEX, confidence=conf, reason=reason)

    # 1b. MIXED - "Extract the plan name" has a reasoning cue AND a simple one; a keyword cannot
    # tell the noun "plan" from the verb, so hedge on the middle tier rather than pay frontier.
    if has_reason:
        logger.info("classify -> medium (mixed cues)")
        return Classification(complexity=TaskComplexity.MEDIUM, confidence=0.6,
                              reason="reasoning and simple-task cues")

    # 2. SIMPLE - a mechanical cue, or short enough to be low-risk on the SLM.
    if has_simple:
        logger.info("classify -> simple (simple-task cue)")
        return Classification(complexity=TaskComplexity.SIMPLE, confidence=0.9,
                              reason="simple-task cue")
    if n <= settings.simple_max_chars:
        # Short but no explicit cue - lean SIMPLE, but with LOW confidence so the router's
        # route-up safety valve can bump it to MEDIUM. This is the ambiguous case.
        logger.info("classify -> simple (short, low confidence)")
        return Classification(complexity=TaskComplexity.SIMPLE, confidence=0.55,
                              reason="short input, no clear cue")

    # 3. MEDIUM - the default middle tier.
    logger.info("classify -> medium (default)")
    return Classification(complexity=TaskComplexity.MEDIUM, confidence=0.6,
                          reason="no decisive cue")
