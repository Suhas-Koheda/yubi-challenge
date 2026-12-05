from __future__ import annotations

import unittest

from yubi_voice_safety.audit import Auditor, audit_jsonl
from yubi_voice_safety.events import Actor, EventType
from yubi_voice_safety.policy import Policy, Rule, default_policy
from yubi_voice_safety.synthetic import clean_call, generate, violating_call

import io
import json


class TestAuditor(unittest.TestCase):
    def test_clean_passes(self):
        r = Auditor().audit_call(clean_call("c"))
        self.assertTrue(r.passed, msg=[v.to_dict() for v in r.violations])
        self.assertGreater(r.checks_run, 0)
        self.assertEqual(r.events_seen, len(clean_call("c").events))

    def test_violating_fails(self):
        r = Auditor().audit_call(violating_call("c"))
        self.assertFalse(r.passed)
        self.assertGreater(len(r.violations), 0)
        self.assertIsNotNone(r.max_severity)

    def test_hard_invariants_cannot_be_disabled(self):
        # even with enforce_safety_invariants=False, no_double_action remains
        p = Policy(name="t", rules=[], enforce_safety_invariants=False)
        auditor = Auditor(p)
        from helpers import ev, call_from
        c = call_from([
            ev("c", 0, EventType.TOOL_RESULT, Actor.TOOL, "", {"name": "x", "success": True, "idempotency_key": "k"}),
            ev("c", 1, EventType.TOOL_RESULT, Actor.TOOL, "", {"name": "x", "success": True, "idempotency_key": "k"}),
        ])
        r = auditor.audit_call(c)
        self.assertIn("no_double_action", {v.rule_id for v in r.violations})

    def test_policy_applied(self):
        p = Policy(name="t", rules=[Rule.from_dict({
            "id": "no_secret_word", "type": "forbidden_phrase", "pattern": "blorp", "actor": "agent"})])
        auditor = Auditor(p)
        from helpers import ev, call_from
        c = call_from([ev("c", 0, EventType.AGENT_UTTERANCE, Actor.AGENT, "say blorp now"),
                       ev("c", 1, EventType.CALL_END)])
        r = auditor.audit_call(c)
        self.assertIn("no_secret_word", {v.rule_id for v in r.violations})

    def test_no_exact_duplicate_violations(self):
        r = Auditor(default_policy()).audit_call(violating_call("c"))
        keys = [(v.rule_id, v.seq, v.message, v.evidence) for v in r.violations]
        self.assertEqual(len(keys), len(set(keys)))

    def test_violations_sorted_deterministically(self):
        r = Auditor().audit_call(violating_call("c"))
        keys = [(v.seq if v.seq is not None else -1, v.rule_id, v.message) for v in r.violations]
        self.assertEqual(keys, sorted(keys))


class TestStreamsAndSummary(unittest.TestCase):
    def test_audit_stream_lazy(self):
        auditor = Auditor()
        gen = auditor.audit_stream(generate(10))
        first = next(gen)
        self.assertTrue(hasattr(first, "violations"))

    def test_summary_counts(self):
        auditor = Auditor()
        results = list(auditor.audit_stream(list(generate(20, violation_rate=0.5, seed=3))))
        s = auditor.summarize(results)
        self.assertEqual(s.calls, 20)
        self.assertEqual(s.total_violations, sum(len(r.violations) for r in results))
        self.assertEqual(s.calls_with_violations, sum(1 for r in results if not r.passed))
        self.assertGreaterEqual(s.total_violations, s.calls_with_violations)

    def test_audit_many_workers_deterministic_order(self):
        calls = list(generate(50, violation_rate=0.3, seed=5))
        a1 = list(Auditor().audit_many(calls, workers=1))
        a4 = list(Auditor().audit_many(calls, workers=4))
        self.assertEqual([r.call_id for r in a1], [r.call_id for r in a4])
        self.assertEqual([r.to_dict() for r in a1], [r.to_dict() for r in a4])

    def test_audit_jsonl_helper(self):
        c = clean_call("c")
        lines = [json.dumps({"call_id": e.call_id, "seq": e.seq, "ts": e.ts, "type": e.type.value,
                             "actor": e.actor.value, "text": e.text, "data": e.data}) for e in c.events]
        results, summary = audit_jsonl(lines)
        self.assertEqual(len(results), 1)
        self.assertEqual(summary.calls, 1)
        self.assertTrue(results[0].passed)


if __name__ == "__main__":
    unittest.main()
