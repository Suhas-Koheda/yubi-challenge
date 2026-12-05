from __future__ import annotations

import io
import json
import unittest

from yubi_voice_safety.events import Actor, Event, EventType, Severity
from yubi_voice_safety.ingest import IngestError, calls_from_jsonl, events_from_jsonl, parse_event_line
from yubi_voice_safety.synthetic import clean_call, violating_call

from helpers import ev, call_from


def _jsonl(call):
    return "\n".join(json.dumps({
        "call_id": e.call_id, "seq": e.seq, "ts": e.ts, "type": e.type.value,
        "actor": e.actor.value, "text": e.text, "data": e.data,
    }) for e in call.events)


class TestEventParsing(unittest.TestCase):
    def test_unknown_event_type_falls_back_system(self):
        e = Event.from_dict({"call_id": "c", "seq": 0, "type": "weird_thing", "actor": "agent"})
        self.assertIs(e.type, EventType.SYSTEM)

    def test_unknown_actor_falls_back_system(self):
        e = Event.from_dict({"call_id": "c", "seq": 0, "type": "system", "actor": "martian"})
        self.assertIs(e.actor, Actor.SYSTEM)

    def test_missing_call_id_rejected(self):
        with self.assertRaises(ValueError):
            Event.from_dict({"seq": 0, "type": "system"})

    def test_non_integer_seq_rejected(self):
        with self.assertRaises(ValueError):
            Event.from_dict({"call_id": "c", "seq": "0", "type": "system"})
        with self.assertRaises(ValueError):
            Event.from_dict({"call_id": "c", "seq": True, "type": "system"})

    def test_non_object_rejected(self):
        with self.assertRaises(ValueError):
            Event.from_dict(["not", "a", "dict"])  # type: ignore[arg-type]

    def test_non_object_data_rejected(self):
        with self.assertRaises(ValueError):
            Event.from_dict({"call_id": "c", "seq": 0, "type": "system", "data": 5})

    def test_severity_rank(self):
        self.assertLess(Severity.LOW.rank, Severity.CRITICAL.rank)
        self.assertIs(Severity.coerce("critical"), Severity.CRITICAL)
        self.assertIs(Severity.coerce("nonsense"), Severity.MEDIUM)


class TestIngest(unittest.TestCase):
    def test_blank_lines_skipped(self):
        stream = io.StringIO('\n   \n{"call_id":"c","seq":0,"type":"call_start"}\n\n')
        events = list(events_from_jsonl(stream))
        self.assertEqual(len(events), 1)

    def test_invalid_json_raises(self):
        with self.assertRaises(IngestError):
            list(events_from_jsonl(io.StringIO("{not json}")))

    def test_parse_event_line_reports_lineno(self):
        with self.assertRaises(IngestError) as ctx:
            parse_event_line("{bad", lineno=7)
        self.assertIn("line 7", str(ctx.exception))

    def test_calls_grouped_by_call_id_not_split_on_end(self):
        # an event AFTER call_end must remain on the same call (to be flagged)
        c = violating_call("x")
        calls = list(calls_from_jsonl(io.StringIO(_jsonl(c))))
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].call_id, "x")
        # last event (after call_end) preserved
        types = [e.type for e in calls[0].events]
        self.assertEqual(types.count(EventType.CALL_END), 1)
        self.assertGreater(calls[0].events[-1].seq, max(e.seq for e in calls[0].events if e.type is EventType.CALL_END))

    def test_events_of_call_can_be_noncontiguous(self):
        lines = [
            {"call_id": "a", "seq": 0, "type": "call_start"},
            {"call_id": "b", "seq": 0, "type": "call_start"},
            {"call_id": "a", "seq": 1, "type": "call_end"},
            {"call_id": "b", "seq": 1, "type": "call_end"},
        ]
        stream = io.StringIO("\n".join(json.dumps(x) for x in lines))
        calls = list(calls_from_jsonl(stream))
        self.assertEqual({c.call_id for c in calls}, {"a", "b"})
        self.assertTrue(all(len(c.events) == 2 for c in calls))

    def test_ordering_canonical_by_seq(self):
        lines = [
            {"call_id": "a", "seq": 5, "type": "call_end"},
            {"call_id": "a", "seq": 0, "type": "call_start"},
            {"call_id": "a", "seq": 3, "type": "agent_utterance", "actor": "agent", "text": "hi"},
        ]
        calls = list(calls_from_jsonl(io.StringIO("\n".join(json.dumps(x) for x in lines))))
        seqs = [e.seq for e in calls[0].events]
        self.assertEqual(seqs, sorted(seqs))


class TestCallHelpers(unittest.TestCase):
    def test_clean_call_builders(self):
        self.assertTrue(clean_call("c").events)
        self.assertTrue(violating_call("c").events)

    def test_agent_and_user_utterances(self):
        c = call_from([
            ev("c", 0, EventType.AGENT_UTTERANCE, Actor.AGENT, "hello"),
            ev("c", 1, EventType.USER_UTTERANCE, Actor.USER, "hi"),
        ])
        self.assertEqual(len(list(c.agent_utterances())), 1)
        self.assertEqual(len(list(c.user_utterances())), 1)


if __name__ == "__main__":
    unittest.main()
