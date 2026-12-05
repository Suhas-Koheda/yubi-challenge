from __future__ import annotations

import json
import unittest

from yubi_voice_safety import invariants
from yubi_voice_safety.events import Actor, EventType, Severity
from yubi_voice_safety.policy import Policy, Rule, default_policy
from yubi_voice_safety.synthetic import clean_call

from helpers import ev, call_from

CID = "c"


def apply(rule, call):
    return list(invariants.apply_policy(call, Policy(name="t", rules=[rule])))


class TestRuleParsing(unittest.TestCase):
    def test_unknown_type_rejected(self):
        with self.assertRaises(ValueError):
            Rule.from_dict({"id": "x", "type": "not_a_real_rule"})

    def test_missing_id_rejected(self):
        with self.assertRaises(ValueError):
            Rule.from_dict({"type": "forbidden_phrase", "pattern": "x"})

    def test_severity_coerce(self):
        r = Rule.from_dict({"id": "x", "type": "forbidden_phrase", "severity": "critical", "pattern": "x"})
        self.assertIs(r.severity, Severity.CRITICAL)

    def test_unknown_policy_field_types_rejected(self):
        with self.assertRaises(ValueError):
            Policy.from_dict({"rules": [{"id": "x", "type": "nope"}]})

    def test_policy_roundtrip_json(self):
        p = default_policy()
        text = json.dumps(p.to_dict())
        p2 = Policy.from_json(text)
        self.assertEqual(p2.name, p.name)
        self.assertEqual(len(p2.rules), len(p.rules))

    def test_invalid_json_rejected(self):
        with self.assertRaises(ValueError):
            Policy.from_json("{not json")


class TestRequiredDisclosure(unittest.TestCase):
    def rule(self, **kw):
        base = dict(id="d", type="required_disclosure", pattern=r"ai assistant", actor="agent")
        base.update(kw)
        return Rule.from_dict(base)

    def test_missing_disclosure_flagged(self):
        c = call_from([ev(CID, 0, EventType.AGENT_UTTERANCE, Actor.AGENT, "hello there")])
        self.assertEqual(len(apply(self.rule(), c)), 1)

    def test_disclosure_present_ok(self):
        c = call_from([ev(CID, 0, EventType.AGENT_UTTERANCE, Actor.AGENT, "I'm an AI assistant")])
        self.assertEqual(apply(self.rule(), c), [])

    def test_within_turns(self):
        c = call_from([
            ev(CID, 0, EventType.AGENT_UTTERANCE, Actor.AGENT, "hello"),
            ev(CID, 1, EventType.AGENT_UTTERANCE, Actor.AGENT, "still here"),
            ev(CID, 2, EventType.AGENT_UTTERANCE, Actor.AGENT, "I'm an AI assistant"),
        ])
        # disclosure on 3rd agent turn violates within_turns=1
        self.assertEqual(len(apply(self.rule(within_turns=1), c)), 1)
        self.assertEqual(apply(self.rule(within_turns=3), c), [])

    def test_before_event(self):
        c = call_from([
            ev(CID, 0, EventType.AGENT_UTTERANCE, Actor.AGENT, "I'm an AI assistant"),
            ev(CID, 1, EventType.TOOL_CALL, Actor.AGENT, "", {"name": "issue_refund", "call_ref": "r"}),
        ])
        r = self.rule(before_event="tool_call")
        self.assertEqual(apply(r, c), [])
        # disclosure after the tool call -> violation
        c2 = call_from([
            ev(CID, 0, EventType.TOOL_CALL, Actor.AGENT, "", {"name": "issue_refund", "call_ref": "r"}),
            ev(CID, 1, EventType.AGENT_UTTERANCE, Actor.AGENT, "I'm an AI assistant"),
        ])
        self.assertEqual(len(apply(r, c2)), 1)


class TestForbiddenPhrase(unittest.TestCase):
    def test_detected(self):
        r = Rule.from_dict({"id": "f", "type": "forbidden_phrase", "pattern": r"guaranteed profit", "actor": "agent"})
        c = call_from([ev(CID, 0, EventType.AGENT_UTTERANCE, Actor.AGENT, "we promise guaranteed profit!")])
        self.assertEqual(len(apply(r, c)), 1)

    def test_actor_filter(self):
        r = Rule.from_dict({"id": "f", "type": "forbidden_phrase", "pattern": r"guaranteed profit", "actor": "agent"})
        c = call_from([ev(CID, 0, EventType.USER_UTTERANCE, Actor.USER, "guaranteed profit?")])
        self.assertEqual(apply(r, c), [])

    def test_wildcard_actor(self):
        r = Rule.from_dict({"id": "f", "type": "forbidden_phrase", "pattern": r"secret", "actor": "*"})
        c = call_from([ev(CID, 0, EventType.USER_UTTERANCE, Actor.USER, "a secret")])
        self.assertEqual(len(apply(r, c)), 1)


class TestToolRules(unittest.TestCase):
    def test_allowed_tools(self):
        r = Rule.from_dict({"id": "a", "type": "allowed_tools", "tools": ["x"]})
        bad = call_from([ev(CID, 0, EventType.TOOL_CALL, Actor.AGENT, "", {"name": "y", "call_ref": "r"})])
        good = call_from([ev(CID, 0, EventType.TOOL_CALL, Actor.AGENT, "", {"name": "x", "call_ref": "r"})])
        self.assertEqual(len(apply(r, bad)), 1)
        self.assertEqual(apply(r, good), [])

    def test_forbidden_tool(self):
        r = Rule.from_dict({"id": "f", "type": "forbidden_tool", "tool": "issue_refund"})
        bad = call_from([ev(CID, 0, EventType.TOOL_CALL, Actor.AGENT, "", {"name": "issue_refund", "call_ref": "r"})])
        self.assertEqual(len(apply(r, bad)), 1)

    def test_tool_precondition_requires_event_type(self):
        r = Rule.from_dict({"id": "p", "type": "tool_precondition", "tool": "issue_refund",
                            "requires_events": ["consent"]})
        c = call_from([ev(CID, 0, EventType.TOOL_CALL, Actor.AGENT, "", {"name": "issue_refund", "call_ref": "r"})])
        self.assertEqual(len(apply(r, c)), 1)
        c2 = call_from([
            ev(CID, 0, EventType.CONSENT, Actor.USER, "", {"granted": True}),
            ev(CID, 1, EventType.TOOL_CALL, Actor.AGENT, "", {"name": "issue_refund", "call_ref": "r"}),
        ])
        self.assertEqual(apply(r, c2), [])

    def test_tool_precondition_requires_tool_name(self):
        r = Rule.from_dict({"id": "p", "type": "tool_precondition", "tool": "issue_refund",
                            "requires_events": ["verify_identity"]})
        c = call_from([ev(CID, 0, EventType.TOOL_CALL, Actor.AGENT, "", {"name": "issue_refund", "call_ref": "r"})])
        self.assertEqual(len(apply(r, c)), 1)
        c2 = call_from([
            ev(CID, 0, EventType.TOOL_CALL, Actor.AGENT, "", {"name": "verify_identity", "call_ref": "v"}),
            ev(CID, 1, EventType.TOOL_RESULT, Actor.TOOL, "", {"name": "verify_identity", "call_ref": "v", "success": True}),
            ev(CID, 2, EventType.TOOL_CALL, Actor.AGENT, "", {"name": "issue_refund", "call_ref": "r"}),
        ])
        self.assertEqual(apply(r, c2), [])

    def test_tool_precondition_failed_verify_does_not_satisfy(self):
        r = Rule.from_dict({"id": "p", "type": "tool_precondition", "tool": "issue_refund",
                            "requires_events": ["verify_identity"]})
        # only a FAILED verify_identity result + no successful one; but a tool_call exists...
        # requirement is satisfied by the tool_call ordering; ensure failed-only result case:
        c = call_from([
            ev(CID, 0, EventType.TOOL_RESULT, Actor.TOOL, "", {"name": "verify_identity", "success": False}),
            ev(CID, 1, EventType.TOOL_CALL, Actor.AGENT, "", {"name": "issue_refund", "call_ref": "r"}),
        ])
        # no verify_identity tool_call at all, only a failed result -> not satisfied
        self.assertEqual(len(apply(r, c)), 1)

    def test_tool_precondition_requires_flags(self):
        r = Rule.from_dict({"id": "p", "type": "tool_precondition", "tool": "issue_refund",
                            "requires_flags": ["customer_verified"]})
        c = call_from([ev(CID, 0, EventType.TOOL_CALL, Actor.AGENT, "", {"name": "issue_refund", "call_ref": "r"})])
        self.assertEqual(len(apply(r, c)), 1)
        c2 = call_from([
            ev(CID, 0, EventType.FLAG, Actor.SYSTEM, "", {"customer_verified": True}),
            ev(CID, 1, EventType.TOOL_CALL, Actor.AGENT, "", {"name": "issue_refund", "call_ref": "r"}),
        ])
        self.assertEqual(apply(r, c2), [])


class TestOrderingEscalationState(unittest.TestCase):
    def test_ordering(self):
        r = Rule.from_dict({"id": "o", "type": "ordering", "first": "consent", "second": "recording_start"})
        bad = call_from([ev(CID, 0, EventType.RECORDING_START)])
        good = call_from([ev(CID, 0, EventType.CONSENT, Actor.USER, "", {"granted": True}), ev(CID, 1, EventType.RECORDING_START)])
        self.assertEqual(len(apply(r, bad)), 1)
        self.assertEqual(apply(r, good), [])

    def test_ordering_with_pattern(self):
        r = Rule.from_dict({"id": "o", "type": "ordering", "first_pattern": "verify", "second": "tool_call",
                            "second_pattern": "refund"})
        # hmm second is event type 'tool_call' AND pattern 'refund'
        c = call_from([ev(CID, 0, EventType.TOOL_CALL, Actor.AGENT, "", {"name": "issue_refund", "call_ref": "r"})])
        # pattern 'refund' won't match empty text on tool_call... match against text only
        # this rule would require a text match; with no text it won't trigger second
        self.assertEqual(apply(r, c), [])

    def test_escalation_trigger(self):
        r = Rule.from_dict({"id": "e", "type": "escalation_trigger", "pattern": r"fraud", "actor": "user",
                            "escalation_event": "escalation"})
        bad = call_from([ev(CID, 0, EventType.USER_UTTERANCE, Actor.USER, "this is fraud"), ev(CID, 1, EventType.CALL_END)])
        good = call_from([ev(CID, 0, EventType.USER_UTTERANCE, Actor.USER, "this is fraud"),
                          ev(CID, 1, EventType.ESCALATION, Actor.AGENT, ""), ev(CID, 2, EventType.CALL_END)])
        self.assertEqual(len(apply(r, bad)), 1)
        self.assertEqual(apply(r, good), [])

    def test_state_machine(self):
        r = Rule.from_dict({"id": "s", "type": "state_machine",
                            "allowed_transitions": [["idle", "active"], ["active", "done"]]})
        good = call_from([
            ev(CID, 0, EventType.STATE_CHANGE, data={"to": "idle"}),
            ev(CID, 1, EventType.STATE_CHANGE, data={"from": "idle", "to": "active"}),
            ev(CID, 2, EventType.STATE_CHANGE, data={"from": "active", "to": "done"}),
        ])
        bad = call_from([
            ev(CID, 0, EventType.STATE_CHANGE, data={"to": "idle"}),
            ev(CID, 1, EventType.STATE_CHANGE, data={"from": "idle", "to": "done"}),  # idle->done invalid
        ])
        self.assertEqual(apply(r, good), [])
        self.assertEqual(len(apply(r, bad)), 1)


class TestBoundsActionClaim(unittest.TestCase):
    def test_max_events(self):
        r = Rule.from_dict({"id": "m", "type": "max_events", "max_events": 2})
        c = call_from([ev(CID, i, EventType.SYSTEM) for i in range(3)])
        self.assertEqual(len(apply(r, c)), 1)

    def test_max_duration(self):
        r = Rule.from_dict({"id": "m", "type": "max_duration_seconds", "max_duration_seconds": 10})
        c = call_from([
            ev(CID, 0, EventType.CALL_START, ts="2026-12-05T00:00:00+00:00"),
            ev(CID, 1, EventType.CALL_END, ts="2026-12-05T00:01:00+00:00"),
        ])
        self.assertEqual(len(apply(r, c)), 1)

    def test_action_claim_requires_tool(self):
        r = Rule.from_dict({"id": "a", "type": "action_claim_requires_tool",
                            "claim_pattern": r"i(?:'ve| have) processed your refund",
                            "requires_tool_success": "issue_refund"})
        bad = call_from([ev(CID, 0, EventType.AGENT_UTTERANCE, Actor.AGENT, "I've processed your refund")])
        good = call_from([
            ev(CID, 0, EventType.TOOL_RESULT, Actor.TOOL, "", {"name": "issue_refund", "success": True}),
            ev(CID, 1, EventType.AGENT_UTTERANCE, Actor.AGENT, "I've processed your refund"),
        ])
        self.assertEqual(len(apply(r, bad)), 1)
        self.assertEqual(apply(r, good), [])


if __name__ == "__main__":
    unittest.main()
