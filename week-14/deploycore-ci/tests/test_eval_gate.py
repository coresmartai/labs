"""The gate must have teeth.

The OpenAI client is stubbed (see tests/conftest.py) and the stub honours
PROMPT_VERSION, so these run offline and still exercise the real regression: the
shipped prompt scores 1.00 and exits 0, answer-v3 scores 0.00 and exits 1. Same code
between the two; only the prompt file changed. For a genuine live call see
`tests_live/` (`pytest tests_live -q`, needs a real key).
"""
from app import config
from app.llm import load_answer_template
from app.eval import load_golden_set, run_eval
from eval_gate import main


def test_gate_runs_end_to_end_on_the_shipped_prompt():
    """The gate scores the whole golden set through the shipped answer path."""
    report = run_eval()
    assert report.prompt_version == "answer-v4"
    assert report.total == len(report.cases) == 5
    assert report.pass_rate == 1.0            # deterministic stub: all 5 cases pass
    assert report.gate_passed is True
    assert main() == 0                        # the CLI exit code CI reads


def test_the_weaker_prompt_drops_the_citation_instruction(monkeypatch):
    """Why answer-v3 fails the gate: no code changes, the prompt just stops asking
    for citations - and the gate turns that into a non-zero exit."""
    v4 = load_answer_template("answer-v4")
    v3 = load_answer_template("answer-v3")
    assert "[n]" in v4, "answer-v4 is the citation prompt"
    assert "[n]" not in v3, "answer-v3 is the pre-citation prompt"

    # The teeth: same code, only the prompt file changed, and the gate now blocks.
    monkeypatch.setenv("PROMPT_VERSION", "answer-v3")
    config.get_settings.cache_clear()
    report = run_eval()
    assert report.prompt_version == "answer-v3"
    assert report.pass_rate == 0.0            # no citations -> nothing is groundable
    assert report.gate_passed is False
    assert main() == 1                        # CI reads this and blocks build/deploy


def test_threshold_comes_from_config_not_from_code(monkeypatch):
    """A threshold you can tune is one a team actually maintains. (No API call.)"""
    monkeypatch.setenv("EVAL_THRESHOLD", "0.99")
    config.get_settings.cache_clear()
    assert config.get_settings().eval_threshold == 0.99


def test_golden_set_cases_are_well_formed():
    cases = load_golden_set()
    assert len(cases) == 5
    for case in cases:
        assert {"id", "question", "expect_markers", "min_groundedness"} <= set(case)
        assert case["expect_markers"], f"{case['id']} asserts nothing"
