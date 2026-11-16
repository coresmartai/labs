"""Latency - a histogram, read at percentiles, never as a mean.

TASK 2. Three rules this module exists to make hard to break:

1. Percentiles come from a histogram whose bucket bounds are CONFIGURED around the
   values we care about (``LATENCY_BUCKETS_MS``), because the bucket width is the
   error bound on every percentile read from it.
2. Quantiles are estimated the way Prometheus' ``histogram_quantile`` does: find the
   bucket holding the target rank and interpolate linearly inside it.
3. Never average quantiles across instances. Merge the histograms (sum the bucket
   counts), then compute the quantile from the merged histogram.
"""
from __future__ import annotations

import bisect
import threading
from typing import Iterable

from app.config import get_settings


class LatencyHistogram:
    """Cumulative-free histogram: ``counts[i]`` is observations in bucket i.

    Bucket i covers ``(bounds[i-1], bounds[i]]`` with an implicit lower bound of 0
    for the first bucket, and a final +Inf bucket for anything above the last bound.
    """

    def __init__(self, bounds: Iterable[float]):
        self.bounds = sorted(float(b) for b in bounds)
        if not self.bounds:
            raise ValueError("a histogram needs at least one bucket bound")
        self.counts = [0] * (len(self.bounds) + 1)   # +1 for the +Inf bucket
        self._lock = threading.Lock()

    @property
    def total(self) -> int:
        return sum(self.counts)

    def observe(self, value_ms: float) -> None:
        i = bisect.bisect_left(self.bounds, value_ms)
        with self._lock:
            self.counts[i] += 1

    def merge(self, other: "LatencyHistogram") -> "LatencyHistogram":
        """TODO(TASK 2): sum two histograms with identical bounds (ValueError otherwise)."""
        raise NotImplementedError("TASK 2")

    def quantile(self, q: float) -> float | None:
        """TODO(TASK 2): Prometheus-style estimate. Find the bucket holding rank q*total
        and interpolate linearly from its lower to its upper bound. None when empty;
        the highest finite bound for anything in the +Inf bucket."""
        raise NotImplementedError("TASK 2")

    def snapshot(self) -> dict:
        return {
            "count": self.total,
            "p50_ms": self.quantile(0.50),
            "p95_ms": self.quantile(0.95),
            "p99_ms": self.quantile(0.99),
            "buckets_ms": self.bounds,
            "counts": list(self.counts),
        }


_HIST: LatencyHistogram | None = None


def latency_histogram() -> LatencyHistogram:
    """The process-wide /ask latency histogram, built from configured buckets."""
    global _HIST
    if _HIST is None:
        _HIST = LatencyHistogram(get_settings().latency_buckets_ms)
    return _HIST


def reset_latency_histogram() -> None:
    global _HIST
    _HIST = None
