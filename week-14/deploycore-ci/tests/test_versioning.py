"""Guard one of the two, as tests: the behavioural inputs are pinned and versioned.

A team norm nobody can forget is a norm with a failing test behind it. These are
the tests that turn "always pin the model" and "prompts are versioned files" from
good intentions into red checks on a pull request. Guard two - did the answers get
worse? - is the eval gate, over in test_eval_gate.py."""
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.llm import PROMPT_DIR, load_answer_template
from app.main import app

client = TestClient(app)
PKG = Path(__file__).parent.parent

#: Every model id written down anywhere in the package.
#: Note it matches model ids specifically, not the word "latest" - `ubuntu-latest`
#: in ci.yml is a GitHub runner label, not a model, and a guard that shouts about
#: it is a guard the team switches off.
_MODEL_ID = re.compile(r"\bgpt-[A-Za-z0-9.\-]+")

#: A pinned id ends in a date. `gpt-5.4-mini` and `gpt-5.4-mini-latest` do not.
_DATED = re.compile(r"-\d{4}-\d{2}-\d{2}$")

#: Files where a model id can realistically be written down.
_PINNED_FILES = (
    "app/config.py",
    ".env.example",
    "docker-compose.yml",
    ".github/workflows/ci.yml",
)


@pytest.mark.parametrize("name", _PINNED_FILES)
def test_model_pin_is_enforced(name: str):
    """No unpinned model id anywhere - the guard that fails the build on a re-pin.

    The incident this prevents: two deploys of the identical commit answer
    differently, because the alias moved underneath them between Tuesday and
    Thursday and nothing in the repo records that it did.
    """
    text = (PKG / name).read_text(encoding="utf-8")
    unpinned = [m for m in _MODEL_ID.findall(text) if not _DATED.search(m)]
    assert not unpinned, f"unpinned model id(s) in {name}: {unpinned} - pin to a dated id"


def test_the_pin_is_a_dated_id(monkeypatch):
    """`gpt-5.4-mini` is not a pin. `gpt-5.4-mini-2026-03-17` is.

    The file scan above cannot see `.env` - it is personal and untracked, so it is not
    in _PINNED_FILES. But `.env` OUTRANKS the dated default in app/config.py, so it is
    the one place an alias can win silently. This assertion is the only guard that
    covers it, which is why it drops conftest's hermetic OPENAI_MODEL pin and reads
    what the app would actually resolve at runtime.
    """
    assert re.search(r"gpt-[\d.]+-\w+-\d{4}-\d{2}-\d{2}", (PKG / "app/config.py").read_text())
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    get_settings.cache_clear()
    resolved = get_settings().openai_model
    assert re.search(r"-\d{4}-\d{2}-\d{2}$", resolved), (
        f"{resolved!r} is not a dated pin - check OPENAI_MODEL in your .env"
    )


def test_prompts_are_versioned_files():
    """Every prompt ships as a file whose name carries its version.

    An unversioned `answer.txt` is the failure mode: it makes "which prompt was
    live when this answer was generated?" unanswerable after the fact.
    """
    assert not (PROMPT_DIR / "answer.txt").exists(), "prompt files must carry a version in the name"
    versions = sorted(p.stem for p in PROMPT_DIR.glob("answer-*.txt"))
    assert versions == ["answer-v3", "answer-v4"]
    assert (PROMPT_DIR / "system.txt").exists()


def test_active_prompt_version_resolves_to_a_file():
    """A deploy pinned to a prompt version that does not exist must fail loudly."""
    assert "{context}" in load_answer_template() and "{question}" in load_answer_template()
    with pytest.raises(FileNotFoundError):
        load_answer_template("answer-v99")


def test_version_route_serves_the_provenance_triple(monkeypatch):
    monkeypatch.setenv("GIT_SHA", "abc1234")
    body = client.get("/version").json()
    assert set(body) == {"prompt_version", "model", "git_sha"}
    assert body["prompt_version"] == get_settings().prompt_version == "answer-v4"
    assert body["model"] == get_settings().openai_model
    assert body["git_sha"] == "abc1234"


def test_image_is_stamped_with_the_git_sha():
    """The stamp starts in the Dockerfile: CI passes GIT_SHA in as a build arg."""
    dockerfile = (PKG / "Dockerfile").read_text(encoding="utf-8")
    assert "ARG GIT_SHA" in dockerfile and "ENV GIT_SHA=$GIT_SHA" in dockerfile


def test_pipeline_graph_is_the_shipping_policy():
    """The dependency graph in ci.yml IS the policy - assert it, don't trust it."""
    ci = (PKG / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    for job in ("test:", "eval-gate:", "build:", "deploy:"):
        assert job in ci, f"missing job {job}"
    assert "needs: test" in ci                              # eval-gate waits for tests
    assert "needs: eval-gate" in ci                         # build waits for the gate
    assert "needs: [test, eval-gate, build]" in ci          # deploy waits for all three
    assert "if: github.ref == 'refs/heads/main'" in ci      # PRs run everything but deploy
    assert "python eval_gate.py" in ci
