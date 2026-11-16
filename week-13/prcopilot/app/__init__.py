"""PRCopilot - Project 26, a PR-review assistant on the WorkbenchAI shell.

A streaming chat backend (SSE) that emits typed frames - tokens, citations,
tool traces, and approval gates - plus a feedback loop that turns a thumbs-down
or a correction into BreakRAG-shaped eval signals.
"""
from __future__ import annotations

__version__ = "0.1.0"
