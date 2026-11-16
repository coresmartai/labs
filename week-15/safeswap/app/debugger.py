"""Hallucination debugger - the hallucination decision tree as deterministic code.

A 'hallucination' is a symptom with four different root causes, and each one has a
different fix. Guessing wastes hours. This module walks the same tree every time,
in priority order, and returns a single root-cause hypothesis plus the fix that
belongs to the layer that owns it (Model / Retrieval / Tool / Memory).

It calls no LLM and touches no network: a diagnosis must be reproducible, so the
same signals always yield the same verdict.
"""
from __future__ import annotations

import logging

from app.schemas import Diagnosis, DiagnoseRequest, RootCause

logger = logging.getLogger(__name__)


def diagnose(signals: DiagnoseRequest) -> Diagnosis:
    """Return the most likely root cause for one bad response.

    Order matters. We rule out the cheapest, most mechanical cause first
    (parsing) and the most expensive judgement call last (model capability).
    """
    # 1. Parsing failure - the output never became structured data. This is the
    #    Tool layer: the contract, not the content, is broken. Check it first
    #    because it masquerades as every other failure.
    if not signals.output_parsed:
        logger.info("diagnose -> parsing_failure (output did not parse)")
        return Diagnosis(
            root_cause=RootCause.PARSING_FAILURE,
            confidence=0.9,
            diagnostic_test="Re-run with the raw model text logged; confirm it never matched the schema.",
            recommended_fix="Tighten the output contract and add the parsing-fallback ladder "
            "(retry -> correction prompt -> circuit breaker). See app/enforcement.py.",
            layer="Tool",
        )

    # 2. Retrieval gap - the model answered from thin air because the right
    #    document was never in context. Two tells: nothing retrieved / weak top
    #    score, OR the wrong claim is simply absent from what was retrieved.
    weak_retrieval = signals.retrieval_hits == 0 or signals.top_score < 0.5
    if weak_retrieval or not signals.claim_supported_by_context:
        logger.info("diagnose -> retrieval_gap (hits=%s top=%.2f supported=%s)",
                    signals.retrieval_hits, signals.top_score, signals.claim_supported_by_context)
        return Diagnosis(
            root_cause=RootCause.RETRIEVAL_GAP,
            confidence=0.8,
            diagnostic_test="Print the retrieved chunks. Is the answer's source actually among them?",
            recommended_fix="Fix retrieval, not the prompt: re-chunk, raise top_k, or lower the "
            "similarity threshold. The model is fine; it was fed the wrong context.",
            layer="Retrieval",
        )

    # 3. Prompt ambiguity - context was present and parseable, but the instruction
    #    let the model choose wrong. The fix is words, not models or retrieval.
    if not signals.instruction_is_specific:
        logger.info("diagnose -> prompt_ambiguity (instruction underspecified)")
        return Diagnosis(
            root_cause=RootCause.PROMPT_AMBIGUITY,
            confidence=0.7,
            diagnostic_test="Read the prompt cold. Could a careful human produce the wrong output "
            "and still be 'following instructions'? If yes, it's the prompt.",
            recommended_fix="Name the exact output, constraints, and edge cases in the prompt; "
            "version the change and run the regression gate before shipping.",
            layer="Model",
        )

    # TODO(TASK 1): the fifth surface. If upstream is clean and the same question gets the
    # right answer in a fresh session (signals.fresh_session_correct), return a
    # MEMORY_STALE diagnosis on the Memory layer, with its own test and fix.

    # 5. Model mismatch - upstream is clean and the model still can't do it. It is the
    #    leaf left once the other three are ruled out - a hypothesis until the capability
    #    test (does a stronger model get the same input right?) confirms it. Only a
    #    confirmed gap earns an upgrade: if a stronger model fails too, upgrading won't help.
    confirmed = signals.stronger_model_succeeds
    logger.info("diagnose -> model_mismatch (upstream clean, capability ceiling%s)",
                "" if confirmed else ", unconfirmed")
    if confirmed:
        fix = ("Upgrade the model (run the frozen-test-set A/B in app/upgrade.py first) "
               "or decompose the task. Do not patch a capability gap with more prompt text.")
    else:
        fix = ("Unconfirmed - no stronger model has got this input right yet. Run the capability "
               "test first. If a stronger model also fails, an upgrade will not fix it: decompose "
               "the task and recheck the upstream signals. Upgrade only after the test passes, "
               "with the frozen-test-set A/B in app/upgrade.py first.")
    return Diagnosis(
        root_cause=RootCause.MODEL_MISMATCH,
        confidence=0.6 if confirmed else 0.5,
        diagnostic_test="Run the same input on a stronger model. If it succeeds, the task "
        "exceeded the current model's capability.",
        recommended_fix=fix,
        layer="Model",
    )
