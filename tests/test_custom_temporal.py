from __future__ import annotations

import unittest

from yubi_voice_safety import invariants, temporal
from yubi_voice_safety.events import Actor, EventType
from yubi_voice_safety.policy import Policy, Rule

from helpers import ev, call_from

CID = "c"


class TestFormulaFromDict(unittest.TestCase):
    def test_roundtrip_ops(self):
        f = temporal.formula_from_dict({
            "op": "always",
            "sub": {"op": "implies",
                    "left": {"op": "prop", "event_type": "recording_start"},
                    "right": {"op": "eventually", "sub": {"op": "prop", "event_type": "call_end"}}},
        })
        self.assertIsInstance(f, temporal.Always)

    def test_unknown_op_rejected(self):
        with self.assertRaises(ValueError):
            temporal.formula_from_dict({"op": "frobnicate"})


class TestCustomTemporalRule(unittest.TestCase):
    def test_custom_temporal_applied(self):
        # require: recording_start => eventually call_end
        rule = Rule.from_dict({
            "id": "rec_then_end", "type": "custom_temporal",
            "formula": {"op": "always", "sub": {
                "op": "implies",
                "left": {"op": "prop", "event_type": "recording_start"},
                "right": {"op": "eventually", "sub": {"op": "prop", "event_type": "call_end"}}}},
        })
        policy = Policy(name="t", rules=[rule])
        good = call_from([ev(CID, 0, EventType.RECORDING_START), ev(CID, 1, EventType.CALL_END)])
        bad = call_from([ev(CID, 0, EventType.RECORDING_START)])
        self.assertEqual(list(invariants.apply_policy(good, policy)), [])
        v = list(invariants.apply_policy(bad, policy))
        self.assertEqual(len(v), 1)
        self.assertEqual(v[0].rule_id, "rec_then_end")

    def test_ordering_custom_temporal(self):
        rule = Rule.from_dict({
            "id": "consent_first", "type": "custom_temporal",
            "formula": {"op": "before",
                        "first": {"op": "prop", "event_type": "consent"},
                        "second": {"op": "prop", "event_type": "recording_start"}},
        })
        policy = Policy(name="t", rules=[rule])
        good = call_from([ev(CID, 0, EventType.CONSENT, Actor.USER, "", {"granted": True}), ev(CID, 1, EventType.RECORDING_START)])
        bad = call_from([ev(CID, 0, EventType.RECORDING_START)])
        self.assertEqual(list(invariants.apply_policy(good, policy)), [])
        self.assertEqual(len(list(invariants.apply_policy(bad, policy))), 1)


if __name__ == "__main__":
    unittest.main()
