"""Throughput benchmark: audit N synthetic calls; report calls/sec + memory.

Scale target from the assignment is 100,000 calls/day.  We measure steady
state per-call cost; at ~1.16 calls/sec average a single core has large
headroom, and `workers` enables horizontal scaling.
"""
from __future__ import annotations

import resource
import time

from .audit import Auditor
from .policy import default_policy
from .synthetic import generate

SECONDS_PER_DAY = 86400.0
DAILY_TARGET = 100_000


def run(n: int = 100_000, *, violation_rate: float = 0.01, workers: int = 1, seed: int = 0) -> dict:
    calls = generate(n, seed=seed, violation_rate=violation_rate)
    auditor = Auditor(default_policy())

    start = time.perf_counter()
    summary = auditor.summarize(auditor.audit_many(calls, workers=workers))
    elapsed = time.perf_counter() - start
    calls_per_sec = n / elapsed if elapsed > 0 else float("inf")
    per_call_us = (elapsed / n) * 1e6 if n else 0.0
    daily_capacity = calls_per_sec * SECONDS_PER_DAY
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    return {
        "n_calls": n,
        "elapsed_seconds": round(elapsed, 4),
        "calls_per_second": round(calls_per_sec, 1),
        "microseconds_per_call": round(per_call_us, 2),
        "estimated_daily_capacity": round(daily_capacity),
        "daily_target": DAILY_TARGET,
        "headroom_vs_target": round(daily_capacity / DAILY_TARGET, 1),
        "workers": workers,
        "peak_rss_kb": peak_kb,
        "summary": summary.to_dict(),
    }
