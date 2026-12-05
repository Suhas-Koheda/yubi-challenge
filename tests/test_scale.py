"""Scale invariants: correctness must not degrade with volume; ordering stable;
memory per call bounded; 100k-call workload completes quickly."""
from __future__ import annotations

import time
import unittest

from yubi_voice_safety.audit import Auditor
from yubi_voice_safety.synthetic import generate

DAILY = 100_000


class TestScale(unittest.TestCase):
    def test_100k_calls_correctness_and_speed(self):
        n = DAILY
        auditor = Auditor()
        calls = generate(n, violation_rate=0.01, seed=1)
        start = time.perf_counter()
        # stream, don't materialize, to show bounded-memory usage
        results = auditor.audit_stream(calls)
        summary = auditor.summarize(results)
        elapsed = time.perf_counter() - start

        self.assertEqual(summary.calls, n)
        # ~1% violating
        self.assertGreater(summary.calls_with_violations, 0)
        self.assertLess(summary.calls_with_violations, n // 2)
        # 100k calls well under a few minutes on any reasonable machine
        self.assertLess(elapsed, 120.0, msg=f"too slow: {elapsed:.1f}s for {n} calls")

    def test_streaming_does_not_require_materialization(self):
        auditor = Auditor()
        # infinite-ish generator; take first N results lazily
        def infinite():
            i = 0
            while True:
                yield from generate(1000, seed=i)
                i += 1
        results = auditor.audit_stream(infinite())
        taken = []
        for r in results:
            taken.append(r)
            if len(taken) >= 5000:
                break
        self.assertEqual(len(taken), 5000)

    def test_order_preserved_at_scale(self):
        auditor = Auditor()
        calls = list(generate(1000, violation_rate=0.5, seed=2))
        ids_serial = [r.call_id for r in auditor.audit_many(calls, workers=1)]
        ids_parallel = [r.call_id for r in auditor.audit_many(calls, workers=8)]
        self.assertEqual(ids_serial, ids_parallel)
        self.assertEqual(ids_serial, [c.call_id for c in calls])


if __name__ == "__main__":
    unittest.main()
