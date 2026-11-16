"""The upgrade decision log - TASK 5. Every A/B run can leave a paper trail.

"Why are we on this model?" is asked six months later, usually while something is broken.
An entry records what was compared, on which ruler, with what result, and the rollback
trigger decided in advance. It is appended, never rewritten.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from app.config import get_settings
from app.schemas import UpgradeReport


def append_entry(report: UpgradeReport) -> Path:
    """TODO(TASK 5): append one markdown entry to settings.decision_log_path: models, frozen
    set size and hash, scoring prompt SHA, both scores, delta, vetoes, verdict, rollback
    trigger, and a "Signed off by" line. Append; never rewrite."""
    raise NotImplementedError("TASK 5")
