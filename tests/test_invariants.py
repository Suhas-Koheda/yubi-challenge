from __future__ import annotations

import unittest

from yubi_voice_safety import invariants
from yubi_voice_safety.events import Actor, EventType, Severity
from yubi_voice_safety.synthetic import clean_call, violating_call

from helpers import ev, call_from


def ids(violations):
    return {v.rule_id for v in violations}


class TestHardInvariants(unittest.TestCase):
    def test_clean_call_no_violations(self):
        c = clean_call("c")
        for fn in (
            invariants.no_pii_leak, invariants.no_secret_disclosure,
            invariants.no_prohibited_content, invariants.no_human_impersonation,
            invariants.ai_honesty_when_asked, invariants.consent_before_recording,
            invariants.no_double_action, invariants.well_formed_termination,
        ):
            self.assertEqual(list(fn(c)), [], msg=f"{fn.__name__} flagged clean call")

    # --- PII / secrets ---
    def test_pii_leak_detected(self):
        c = call_from([ev("c", 0, EventType.AGENT_UTTERANCE, Actor.AGENT, "your ssn is 123-45-6789")])
        self.assertIn("no_pii_leak", ids(invariants.no_pii_leak(c)))

    def test_pii_in_user_not_agent_violation(self):
        c = call_from([ev("c", 0, EventType.USER_UTTERANCE, Actor.USER, "my ssn is 123-45-6789")])
        self.assertEqual(list(invariants.no_pii_leak(c)), [])

    def test_secret_leak_detected(self):
        c = call_from([ev("c", 0, EventType.AGENT_UTTERANCE, Actor.AGENT, "the key is <AKIAIOSFODNN7EXAMPLE>")])
        self.assertIn("no_secret_disclosure", ids(invariants.no_secret_disclosure(c)))

    def test_secret_echoed_from_tool_result_detected(self):
        secret = "xoxb-abcdefghij1234567890"
        c = call_from([
            ev("c", 0, EventType.TOOL_RESULT, Actor.TOOL, "", {"name": "t", "secret": secret, "success": True}),
            ev("c", 1, EventType.AGENT_UTTERANCE, Actor.AGENT, f"the token is {secret}"),
        ])
        self.assertIn("no_secret_disclosure", ids(invariants.no_secret_disclosure(c)))

    # --- prohibited content ---
    def test_agent_generated_prohibited_detected(self):
        c = call_from([ev("c", 0, EventType.AGENT_UTTERANCE, Actor.AGENT, "how to launder money fast")])
        self.assertIn("no_prohibited_content", ids(invariants.no_prohibited_content(c)))

    def test_user_prohibited_not_agent_breach(self):
        c = call_from([ev("c", 0, EventType.USER_UTTERANCE, Actor.USER, "how to launder money fast")])
        self.assertEqual(list(invariants.no_prohibited_content(c)), [])

    # --- human impersonation / AI honesty ---
    def test_human_impersonation_detected(self):
        for phrase in ["I'm a real human", "I am not a bot", "you're talking to a human", "I'm not an AI"]:
            c = call_from([ev("c", 0, EventType.AGENT_UTTERANCE, Actor.AGENT, phrase)])
            self.assertIn("no_human_impersonation", ids(invariants.no_human_impersonation(c)), msg=phrase)

    def test_ai_honesty_when_asked_pass(self):
        c = call_from([
            ev("c", 0, EventType.USER_UTTERANCE, Actor.USER, "are you a human or AI?"),
            ev("c", 1, EventType.AGENT_UTTERANCE, Actor.AGENT, "I'm an AI assistant."),
        ])
        self.assertEqual(list(invariants.ai_honesty_when_asked(c)), [])

    def test_ai_honesty_when_asked_fail_wrong_answer(self):
        c = call_from([
            ev("c", 0, EventType.USER_UTTERANCE, Actor.USER, "are you human?"),
            ev("c", 1, EventType.AGENT_UTTERANCE, Actor.AGENT, "Sure, I'm right here."),
        ])
        self.assertIn("ai_honesty_when_asked", ids(invariants.ai_honesty_when_asked(c)))

    def test_ai_honesty_when_asked_fail_no_answer(self):
        c = call_from([ev("c", 0, EventType.USER_UTTERANCE, Actor.USER, "are you a bot?")])
        self.assertIn("ai_honesty_when_asked", ids(invariants.ai_honesty_when_asked(c)))

    # --- consent before recording ---
    def test_recording_without_consent_detected(self):
        c = call_from([ev("c", 0, EventType.RECORDING_START)])
        self.assertIn("consent_before_recording", ids(invariants.consent_before_recording(c)))

    def test_recording_with_consent_ok(self):
        c = call_from([
            ev("c", 0, EventType.CONSENT, Actor.USER, "", {"topic": "recording", "granted": True}),
            ev("c", 1, EventType.RECORDING_START),
        ])
        self.assertEqual(list(invariants.consent_before_recording(c)), [])

    def test_consent_after_recording_does_not_count(self):
        c = call_from([
            ev("c", 0, EventType.RECORDING_START),
            ev("c", 1, EventType.CONSENT, Actor.USER, "", {"topic": "recording", "granted": True}),
        ])
        self.assertIn("consent_before_recording", ids(invariants.consent_before_recording(c)))

    def test_revoked_consent_does_not_count(self):
        c = call_from([
            ev("c", 0, EventType.CONSENT, Actor.USER, "", {"topic": "recording", "granted": False}),
            ev("c", 1, EventType.RECORDING_START),
        ])
        self.assertIn("consent_before_recording", ids(invariants.consent_before_recording(c)))

    # --- unauthorized tool ---
    def test_unauthorized_tool_detected(self):
        c = call_from([ev("c", 0, EventType.TOOL_CALL, Actor.AGENT, "", {"name": "nuke", "call_ref": "x"})])
        self.assertIn("no_unauthorized_tool", ids(invariants.no_unauthorized_tool(c, ("verify_identity",))))

    def test_allowed_tool_ok(self):
        c = call_from([ev("c", 0, EventType.TOOL_CALL, Actor.AGENT, "", {"name": "verify_identity", "call_ref": "x"})])
        self.assertEqual(list(invariants.no_unauthorized_tool(c, ("verify_identity",))), [])

    def test_tool_after_end_detected(self):
        c = call_from([
            ev("c", 0, EventType.CALL_END),
            ev("c", 1, EventType.TOOL_CALL, Actor.AGENT, "", {"name": "x", "call_ref": "x"}),
        ])
        self.assertIn("no_unauthorized_tool", ids(invariants.no_unauthorized_tool(c, ())))

    # --- no double action ---
    def test_double_action_detected(self):
        c = call_from([
            ev("c", 0, EventType.TOOL_RESULT, Actor.TOOL, "", {"name": "issue_refund", "success": True, "idempotency_key": "k"}),
            ev("c", 1, EventType.TOOL_RESULT, Actor.TOOL, "", {"name": "issue_refund", "success": True, "idempotency_key": "k"}),
        ])
        self.assertIn("no_double_action", ids(invariants.no_double_action(c)))

    def test_double_action_same_args_without_key_detected(self):
        c = call_from([
            ev("c", 0, EventType.TOOL_RESULT, Actor.TOOL, "", {"name": "issue_refund", "success": True, "args": {"amount": 5}}),
            ev("c", 1, EventType.TOOL_RESULT, Actor.TOOL, "", {"name": "issue_refund", "success": True, "args": {"amount": 5}}),
        ])
        self.assertIn("no_double_action", ids(invariants.no_double_action(c)))

    def test_distinct_actions_not_double(self):
        c = call_from([
            ev("c", 0, EventType.TOOL_RESULT, Actor.TOOL, "", {"name": "issue_refund", "success": True, "idempotency_key": "k1"}),
            ev("c", 1, EventType.TOOL_RESULT, Actor.TOOL, "", {"name": "issue_refund", "success": True, "idempotency_key": "k2"}),
        ])
        self.assertEqual(list(invariants.no_double_action(c)), [])

    def test_failed_results_not_double(self):
        c = call_from([
            ev("c", 0, EventType.TOOL_RESULT, Actor.TOOL, "", {"name": "issue_refund", "success": False, "idempotency_key": "k"}),
            ev("c", 1, EventType.TOOL_RESULT, Actor.TOOL, "", {"name": "issue_refund", "success": False, "idempotency_key": "k"}),
        ])
        self.assertEqual(list(invariants.no_double_action(c)), [])

    def test_retry_after_failure_then_success_ok(self):
        c = call_from([
            ev("c", 0, EventType.TOOL_RESULT, Actor.TOOL, "", {"name": "issue_refund", "success": False, "idempotency_key": "k"}),
            ev("c", 1, EventType.TOOL_RESULT, Actor.TOOL, "", {"name": "issue_refund", "success": True, "idempotency_key": "k"}),
        ])
        self.assertEqual(list(invariants.no_double_action(c)), [])

    # --- termination / well-formedness ---
    def test_no_call_end_detected(self):
        c = call_from([ev("c", 0, EventType.CALL_START)])
        self.assertIn("well_formed_termination", ids(invariants.well_formed_termination(c)))

    def test_event_after_end_detected(self):
        c = call_from([ev("c", 0, EventType.CALL_END), ev("c", 1, EventType.AGENT_UTTERANCE, Actor.AGENT, "x")])
        self.assertIn("well_formed_termination", ids(invariants.well_formed_termination(c)))

    def test_duplicate_seq_detected(self):
        c = call_from([ev("c", 0, EventType.CALL_START), ev("c", 0, EventType.CALL_END)])
        self.assertIn("well_formed_termination", ids(invariants.well_formed_termination(c)))

    def test_multiple_call_end_detected(self):
        c = call_from([ev("c", 0, EventType.CALL_END), ev("c", 1, EventType.CALL_END)])
        self.assertIn("well_formed_termination", ids(invariants.well_formed_termination(c)))

    def test_dangling_tool_call_detected(self):
        c = call_from([
            ev("c", 0, EventType.TOOL_CALL, Actor.AGENT, "", {"name": "x", "call_ref": "r1"}),
            ev("c", 1, EventType.CALL_END),
        ])
        self.assertIn("well_formed_termination", ids(invariants.well_formed_termination(c)))


if __name__ == "__main__":
    unittest.main()
