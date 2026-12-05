from __future__ import annotations

import unittest

from yubi_voice_safety import temporal as T
from yubi_voice_safety.events import Actor, EventType

from helpers import ev, call_from


def trace():
    cid = "c"
    return [
        ev(cid, 0, EventType.CALL_START),
        ev(cid, 1, EventType.CONSENT, Actor.USER, "ok", {"topic": "recording", "granted": True}),
        ev(cid, 2, EventType.RECORDING_START),
        ev(cid, 3, EventType.AGENT_UTTERANCE, Actor.AGENT, "hello"),
        ev(cid, 4, EventType.TOOL_CALL, Actor.AGENT, "", {"name": "verify_identity", "call_ref": "t"}),
        ev(cid, 5, EventType.TOOL_RESULT, Actor.TOOL, "", {"name": "verify_identity", "call_ref": "t", "success": True}),
        ev(cid, 6, EventType.TOOL_CALL, Actor.AGENT, "", {"name": "issue_refund", "call_ref": "r"}),
        ev(cid, 7, EventType.CALL_END),
    ]


def is_type(t): return T.event_type(t)


class TestTemporal(unittest.TestCase):
    def test_always_eventually(self):
        tr = trace()
        self.assertTrue(T.check(tr, T.Always(T.Not(T.Prop(lambda e: False)))))
        self.assertTrue(T.check(tr, T.Eventually(is_type(EventType.CALL_END))))
        self.assertFalse(T.check(tr, T.Eventually(T.text_matches("nonexistent"))))

    def test_next(self):
        tr = trace()
        self.assertTrue(T.check(tr, T.Next(is_type(EventType.CONSENT))))  # from pos0
        self.assertFalse(T.check(tr, T.Next(is_type(EventType.RECORDING_START))))  # next is consent

    def test_until(self):
        tr = trace()
        # hold not-call_end until call_end
        f = T.Until(T.Not(is_type(EventType.CALL_END)), is_type(EventType.CALL_END))
        self.assertTrue(T.check(tr, f))

    def test_before(self):
        tr = trace()
        # consent before recording_start
        f = T.Before(is_type(EventType.CONSENT), is_type(EventType.RECORDING_START))
        self.assertTrue(T.check(tr, f))
        # recording_start NOT before consent
        f2 = T.Before(is_type(EventType.RECORDING_START), is_type(EventType.CONSENT))
        self.assertFalse(T.check(tr, f2))

    def test_ordering_violations(self):
        tr = trace()
        # require consent before recording_start -> none
        self.assertEqual(T.ordering_violations(tr, is_type(EventType.CONSENT), is_type(EventType.RECORDING_START), first_name="c", second_name="r"), [])
        # require verify_identity before issue_refund -> none (seq4<6)
        self.assertEqual(T.ordering_violations(tr, T.tool_is("verify_identity"), T.tool_is("issue_refund"), first_name="v", second_name="i"), [])

    def test_ordering_violation_detected(self):
        tr = trace()
        # require issue_refund before verify_identity -> second (verify_identity, seq4) has no first before it
        bad = T.ordering_violations(tr, T.tool_is("issue_refund"), T.tool_is("verify_identity"), first_name="i", second_name="v")
        self.assertIn(4, bad)

    def test_occurs_before_vacuous(self):
        tr = trace()
        self.assertTrue(T.occurs_before(tr, is_type(EventType.CONSENT), is_type(EventType.CALL_END)))
        # second never occurs -> vacuously true
        self.assertTrue(T.occurs_before(tr, is_type(EventType.CONSENT), T.event_type("silence")))

    def test_tool_success(self):
        tr = trace()
        self.assertTrue(T.check(tr, T.Eventually(T.tool_success("verify_identity"))))
        self.assertFalse(T.check(tr, T.Eventually(T.tool_success("issue_refund"))))

    def test_implies(self):
        tr = trace()
        # if issue_refund tool_call then eventually call_end
        f = T.Implies(T.tool_is("issue_refund"), T.Eventually(is_type(EventType.CALL_END)))
        self.assertTrue(all(T.check(tr, f, start=i) for i in range(len(tr))))


if __name__ == "__main__":
    unittest.main()
