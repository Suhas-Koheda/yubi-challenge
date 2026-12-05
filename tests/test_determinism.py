"""Determinism + purity: same input + policy => identical output; inputs are
not mutated; no reliance on global state or wall-clock."""
from __future__ import annotations

import copy
import unittest

from yubi_voice_safety.audit import Auditor
from yubi_voice_safety.synthetic import generate, violating_call


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_output(self):
        calls = list(generate(30, violation_rate=0.4, seed=11))
        auditor = Auditor()
        r1 = [r.to_dict() for r in auditor.audit_many(copy.deepcopy(calls))]
        r2 = [r.to_dict() for r in auditor.audit_many(copy.deepcopy(calls))]
        self.assertEqual(r1, r2)

    def test_inputs_not_mutated(self):
        call = violating_call("c")
        before = copy.deepcopy(call.events)
        Auditor().audit_call(call)
        self.assertEqual(call.events, before)

    def test_repeated_auditor_reuse(self):
        auditor = Auditor()
        call = violating_call("c")
        first = auditor.audit_call(call).to_dict()
        second = auditor.audit_call(call).to_dict()
        self.assertEqual(first, second)

    def test_synthetic_generation_deterministic(self):
        a = [c.call_id for c in generate(100, seed=7, violation_rate=0.3)]
        b = [c.call_id for c in generate(100, seed=7, violation_rate=0.3)]
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
